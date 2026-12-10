#![no_main]
// Malformed or oversized net messages must decode to None, never panic.
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let _ = simkit_net::decode::<net_arena::Input>(data);
});
