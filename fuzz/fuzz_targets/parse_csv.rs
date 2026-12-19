#![no_main]

use libfuzzer_sys::fuzz_target;
use ruxiq_rag::parse::Parser;

// Documents come from untrusted sources: any input must give Ok or Err, never a panic or a hang.
fuzz_target!(|data: &[u8]| {
    let _ = ruxiq_rag::parse::CsvParser::default().parse(data);
});
