//! Shared HTTP client settings.

/// Follows redirects only within the origin of the original request (at most
/// five): credentials sent as custom headers (`x-api-key`, `api-key`, …) are not
/// stripped by the HTTP client on a redirect, so another host must never get them.
pub(crate) fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let same = attempt
            .previous()
            .first()
            .is_some_and(|first| first.origin() == attempt.url().origin());
        if same && attempt.previous().len() <= 5 {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}
