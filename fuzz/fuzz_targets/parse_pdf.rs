#![no_main]

use libfuzzer_sys::fuzz_target;
use ruxiq_rag::parse::Parser;

// Documents come from untrusted sources: any input must give Ok or Err, never a crash or a hang.
//
// `PdfParser` deliberately contains panics from the extraction library with `catch_unwind` (they become
// `Err`). libfuzzer-sys installs a panic hook that aborts on *any* panic, caught or not, so restore the default
// hook here: only panics that escape `parse` (and therefore abort the process) count as findings.
fuzz_target!(
    init: {
        let _ = std::panic::take_hook();
    },
    |data: &[u8]| {
        let _ = ruxiq_rag::parse::PdfParser.parse(data);
    }
);
