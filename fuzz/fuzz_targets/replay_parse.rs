#![no_main]
// Malformed .simrep input must return Err, never panic or over-allocate.
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    if let Ok(r) = simkit_replay::Replay::<boids::Input>::from_bytes(data) {
        let _ = simkit_replay::Player::<boids::Boids>::new(r);
    }
});
