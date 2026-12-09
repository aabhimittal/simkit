//! Transports (spec §15.6) and the deterministic link simulator (§15.7).

use simkit_rng::{NET_LINK, Seed, Stream, dist};
use std::collections::{BTreeMap, VecDeque};
use std::net::{SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex};

/// Player slot; also the peer address on every transport.
pub type PeerId = u8;

pub trait Transport {
    fn send(&mut self, peer: PeerId, bytes: &[u8]);
    fn recv(&mut self, out: &mut Vec<(PeerId, Vec<u8>)>);
    /// Virtual time for transports that simulate delay. Real transports ignore it.
    fn set_now(&mut self, _now_us: u64) {}
}

type Mailboxes = BTreeMap<PeerId, VecDeque<(PeerId, Vec<u8>)>>;

/// In-process perfect link. Create one hub, then one transport per peer.
#[derive(Clone, Default)]
pub struct MemHub(Arc<Mutex<Mailboxes>>);

impl MemHub {
    pub fn transport(&self, me: PeerId) -> MemTransport {
        MemTransport {
            me,
            hub: self.clone(),
        }
    }
}

pub struct MemTransport {
    me: PeerId,
    hub: MemHub,
}

impl Transport for MemTransport {
    fn send(&mut self, peer: PeerId, bytes: &[u8]) {
        let mut h = self.hub.0.lock().unwrap_or_else(|e| e.into_inner());
        h.entry(peer)
            .or_default()
            .push_back((self.me, bytes.to_vec()));
    }
    fn recv(&mut self, out: &mut Vec<(PeerId, Vec<u8>)>) {
        let mut h = self.hub.0.lock().unwrap_or_else(|e| e.into_inner());
        out.extend(h.entry(self.me).or_default().drain(..));
    }
}

/// Network conditions for [`LinkSim`].
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct LinkConfig {
    pub latency_ms: f64,
    /// Uniform ± jitter around the latency.
    pub jitter_ms: f64,
    pub loss: f64,
    /// Probability a packet is held back an extra `2 × jitter + 5 ms`.
    pub reorder: f64,
    pub duplicate: f64,
}

impl LinkConfig {
    /// Parse `"80ms,15ms,2%"` (latency, jitter, loss; later fields optional).
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut c = LinkConfig::default();
        let num = |p: &str, suf: &str| {
            p.trim()
                .trim_end_matches(suf)
                .parse::<f64>()
                .map_err(|e| format!("{p}: {e}"))
        };
        let parts: Vec<&str> = s.split(',').collect();
        if let Some(p) = parts.first() {
            c.latency_ms = num(p, "ms")?;
        }
        if let Some(p) = parts.get(1) {
            c.jitter_ms = num(p, "ms")?;
        }
        if let Some(p) = parts.get(2) {
            c.loss = num(p, "%")? / 100.0;
        }
        if parts.len() > 3 {
            return Err("expected latency,jitter,loss".into());
        }
        Ok(c)
    }
}

/// Wraps any transport and applies latency, jitter, loss, reordering and
/// duplication with draws from the `NET_LINK` RNG domain, delivering at virtual
/// times. A whole session under bad conditions is therefore replayable.
pub struct LinkSim<T: Transport> {
    inner: T,
    cfg: LinkConfig,
    seed: Seed,
    me: PeerId,
    now_us: u64,
    sent: u64,
    // (deliver_at, seq) -> (to, bytes): ordered, so delivery order is deterministic.
    queue: BTreeMap<(u64, u64), (PeerId, Vec<u8>)>,
    pub dropped: u64,
    pub duplicated: u64,
}

impl<T: Transport> LinkSim<T> {
    pub fn new(inner: T, cfg: LinkConfig, seed: Seed, me: PeerId) -> Self {
        Self {
            inner,
            cfg,
            seed,
            me,
            now_us: 0,
            sent: 0,
            queue: BTreeMap::new(),
            dropped: 0,
            duplicated: 0,
        }
    }

    fn flush(&mut self) {
        while let Some(e) = self.queue.first_entry() {
            if e.key().0 > self.now_us {
                break;
            }
            let (to, bytes) = e.remove();
            self.inner.send(to, &bytes);
        }
    }
}

impl<T: Transport> Transport for LinkSim<T> {
    fn send(&mut self, peer: PeerId, bytes: &[u8]) {
        let n = self.sent;
        self.sent += 1;
        let mut s = Stream::new(
            self.seed,
            NET_LINK,
            ((self.me as u64) << 8) | peer as u64,
            n,
        );
        if s.f64_01() < self.cfg.loss {
            self.dropped += 1;
            return;
        }
        let copies = if s.f64_01() < self.cfg.duplicate {
            2
        } else {
            1
        };
        self.duplicated += copies - 1;
        for c in 0..copies {
            let mut ms = self.cfg.latency_ms
                + dist::uniform_f64(&mut s, -self.cfg.jitter_ms, self.cfg.jitter_ms);
            if s.f64_01() < self.cfg.reorder {
                ms += 2.0 * self.cfg.jitter_ms + 5.0;
            }
            let at = self.now_us + (if ms > 0.0 { ms * 1000.0 } else { 0.0 }) as u64;
            self.queue.insert((at, n * 2 + c), (peer, bytes.to_vec()));
        }
        self.flush();
    }

    fn recv(&mut self, out: &mut Vec<(PeerId, Vec<u8>)>) {
        self.flush();
        self.inner.recv(out);
    }

    fn set_now(&mut self, now_us: u64) {
        self.now_us = now_us;
        self.flush();
        self.inner.set_now(now_us);
    }
}

/// Non-blocking UDP. A slot with no address is filled by the first datagram
/// from an unknown address (how a host learns its joiner). No authentication or
/// encryption: not for untrusted public deployment (spec §15.8).
pub struct UdpTransport {
    sock: UdpSocket,
    peers: Vec<Option<SocketAddr>>,
    buf: Vec<u8>,
    pub unknown_dropped: u64,
}

impl UdpTransport {
    pub fn bind(addr: &str, peers: Vec<Option<SocketAddr>>) -> std::io::Result<Self> {
        let sock = UdpSocket::bind(addr)?;
        sock.set_nonblocking(true)?;
        Ok(Self {
            sock,
            peers,
            buf: vec![0; 2048],
            unknown_dropped: 0,
        })
    }
    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.sock.local_addr()
    }
    pub fn set_peer(&mut self, slot: PeerId, addr: SocketAddr) {
        self.peers[slot as usize] = Some(addr);
    }
}

impl Transport for UdpTransport {
    fn send(&mut self, peer: PeerId, bytes: &[u8]) {
        if let Some(Some(a)) = self.peers.get(peer as usize) {
            let _ = self.sock.send_to(bytes, a); // UDP: loss is handled by redundancy
        }
    }
    fn recv(&mut self, out: &mut Vec<(PeerId, Vec<u8>)>) {
        while let Ok((n, from)) = self.sock.recv_from(&mut self.buf) {
            let slot = match self.peers.iter().position(|p| *p == Some(from)) {
                Some(i) => Some(i),
                None => self
                    .peers
                    .iter()
                    .position(Option::is_none)
                    .inspect(|&i| self.peers[i] = Some(from)),
            };
            match slot {
                Some(i) => out.push((i as PeerId, self.buf[..n].to_vec())),
                None => self.unknown_dropped += 1,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_sim_is_deterministic_and_lossy() {
        let run = || {
            let hub = MemHub::default();
            let cfg = LinkConfig {
                latency_ms: 40.0,
                jitter_ms: 10.0,
                loss: 0.1,
                reorder: 0.1,
                duplicate: 0.05,
            };
            let mut a = LinkSim::new(hub.transport(0), cfg, Seed(5), 0);
            let mut b = hub.transport(1);
            let mut got = vec![];
            for ms in 0..400u64 {
                a.set_now(ms * 1000);
                if ms < 200 {
                    a.send(1, &[ms as u8]);
                }
                b.recv(&mut got);
            }
            (
                got.into_iter().map(|(_, v)| v[0]).collect::<Vec<u8>>(),
                a.dropped,
            )
        };
        let (got, dropped) = run();
        assert_eq!(run(), (got.clone(), dropped));
        assert!(dropped > 5 && dropped < 40, "{dropped}");
        assert!(
            got.windows(2).any(|w| w[0] > w[1]),
            "expected some reordering"
        );
    }

    #[test]
    fn parse_link_string() {
        let c = LinkConfig::parse("80ms,15ms,2%").unwrap();
        assert_eq!((c.latency_ms, c.jitter_ms), (80.0, 15.0));
        assert!((c.loss - 0.02).abs() < 1e-12);
        assert!(LinkConfig::parse("x").is_err());
    }

    #[test]
    fn udp_loopback_learns_peer() {
        let mut host = UdpTransport::bind("127.0.0.1:0", vec![None, None]).unwrap();
        host.set_peer(0, host.local_addr().unwrap());
        let mut join =
            UdpTransport::bind("127.0.0.1:0", vec![Some(host.local_addr().unwrap()), None])
                .unwrap();
        join.send(0, b"hi");
        let mut got = vec![];
        for _ in 0..200 {
            host.recv(&mut got);
            if !got.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(got, vec![(1, b"hi".to_vec())]);
    }
}
