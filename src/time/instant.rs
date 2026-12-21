use super::utc_pre1972;
use super::{InstantError, TimeScale};
use serde::{Deserialize, Serialize};

/// Local result alias used by [`Instant`] constructors.
type Result<T> = std::result::Result<T, InstantError>;

// Days in the month, neglecting leap years
const MDAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

/// Microseconds in an 86,400 s day.
const US_PER_DAY: i64 = 86_400_000_000;

/// Proleptic Gregorian leap year.
const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Days in `month` (1–12) of `year`, leap-year aware.
fn days_in_month(year: i32, month: i32) -> i32 {
    if month == 2 && is_leap_year(year) {
        29
    } else {
        MDAYS[(month - 1) as usize] as i32
    }
}

/// A module for handling time and date conversions.  Time is stored natively as
/// a continuous count of TAI microseconds since 1970-01-01 00:00:00 TAI, so
/// leap seconds (and the pre-1972 UTC offsets) are accounted for.
///
/// The Instant struct provides methods for converting to and from Unix time, GPS time,
/// Julian Date, Modified Julian Date, and Gregorian calendar date.
///
/// Why do we need another structure that handles time?
///
/// This structure is necessary as it is time scale aware, i.e. it can
/// handle different time scales such as UTC, TAI, TT, UT1, GPS, etc.
/// This is necessary for high-precision coordinate transforms and orbit propagation.
///
/// The range is about ±292,000 years around 1970. Adding or subtracting a
/// [`Duration`](crate::Duration) with `+` / `-` saturates at its ends (never
/// panics, never wraps); [`checked_add`](Self::checked_add) and
/// [`checked_sub`](Self::checked_sub) return `None` instead.
///
/// # Invalid input
/// The floating-point constructors ([`from_unixtime`](Self::from_unixtime),
/// the MJD / JD constructors, [`from_gps_week_and_second`](Self::from_gps_week_and_second),
/// [`add_utc_days`](Self::add_utc_days)) return [`Instant::INVALID`] for a
/// NaN argument, and the floating-point conversions of an invalid instant
/// (MJD, JD, Unix time) are NaN, so a NaN that enters as a time comes out
/// as NaN instead of as a plausible date. Check with
/// [`is_valid`](Self::is_valid).
///
/// # Leap seconds
/// The leap-second table is compiled in (last entry 2017-01-01); a newly
/// announced leap second needs a new release of the crate.
///
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Instant {
    /// TAI microseconds since 1970-01-01 00:00:00 TAI (the TAI MJD is
    /// `40587 + raw / 86400e6`). This is not Unix time: 1970-01-01 00:00:00
    /// UTC is `raw = 8_000_082`, since TAI − UTC was 8.000082 s then.
    pub raw: i64,
}

/// Leap second table, newest first.
///
/// Each entry is `(t, ls)`:
///
/// * `t` is the internal (continuous) `raw` count, in microseconds, at which
///   the inserted time *begins* — i.e. the instant labelled `23:59:60` on the
///   last day before the new offset takes effect. Equivalently,
///   `t = u + ls_prev`, where `u` is the UTC-basis (leap-second-free, unixtime)
///   microsecond count of the following 00:00:00 UTC and `ls_prev` is the
///   previous entry's offset.
/// * `ls` is TAI − UTC, in microseconds, from `t` onwards.
///
/// The inserted interval is `[t, t + (ls - ls_prev))`: one second for every
/// real leap second.
///
/// The oldest entry is the 1972-01-01 step from pre-1972 UTC (see
/// `utc_pre1972`), whose drifting TAI − UTC had reached 9.892242 s at
/// 1972-01-01 00:00:00 UTC. Its `ls_prev` is that value, so the step is a
/// 0.107758 s inserted interval labelled `1971-12-31T23:59:60.0` to
/// `23:59:60.107757`, and 1971-12-31 is 86,400.107758 SI seconds plus that
/// day's drift (0.002592 s) long.
const LEAP_SECOND_TABLE: [(i64, i64); 28] = [
    (1483228836000000, 37000000), // 2017-01-01
    (1435708835000000, 36000000), // 2015-07-01
    (1341100834000000, 35000000), // 2012-07-01
    (1230768033000000, 34000000), // 2009-01-01
    (1136073632000000, 33000000), // 2006-01-01
    (915148831000000, 32000000),  // 1999-01-01
    (867715230000000, 31000000),  // 1997-07-01
    (820454429000000, 30000000),  // 1996-01-01
    (773020828000000, 29000000),  // 1994-07-01
    (741484827000000, 28000000),  // 1993-07-01
    (709948826000000, 27000000),  // 1992-07-01
    (662688025000000, 26000000),  // 1991-01-01
    (631152024000000, 25000000),  // 1990-01-01
    (567993623000000, 24000000),  // 1988-01-01
    (489024022000000, 23000000),  // 1985-07-01
    (425865621000000, 22000000),  // 1983-07-01
    (394329620000000, 21000000),  // 1982-07-01
    (362793619000000, 20000000),  // 1981-07-01
    (315532818000000, 19000000),  // 1980-01-01
    (283996817000000, 18000000),  // 1979-01-01
    (252460816000000, 17000000),  // 1978-01-01
    (220924815000000, 16000000),  // 1977-01-01
    (189302414000000, 15000000),  // 1976-01-01
    (157766413000000, 14000000),  // 1975-01-01
    (126230412000000, 13000000),  // 1974-01-01
    (94694411000000, 12000000),   // 1973-01-01
    (78796810000000, 11000000),   // 1972-07-01
    // 1972-01-01: +0.107758 s from pre-1972 UTC (see above)
    (63072000000000 + utc_pre1972::DAT_US_AT_END, 10000000),
];

/// Iterate the leap-second table as `(t, ls, ls_prev)`, newest first, where
/// `ls_prev` is the offset in effect before `t` (for the oldest entry, the
/// pre-1972 TAI − UTC at 1972-01-01 00:00:00 UTC).
fn leap_entries() -> impl Iterator<Item = (i64, i64, i64)> {
    LEAP_SECOND_TABLE.iter().enumerate().map(|(i, &(t, ls))| {
        let ls_prev = LEAP_SECOND_TABLE
            .get(i + 1)
            .map_or(utc_pre1972::DAT_US_AT_END, |e| e.1);
        (t, ls, ls_prev)
    })
}

/// TAI − UTC, in microseconds, at the internal `raw` count.
///
/// Inside an inserted (leap-second) interval this is already the new offset,
/// so `raw - microleapseconds(raw)` repeats the last second(s) of the day
/// (e.g. `23:59:59.x` for the whole of `23:59:60.x`), which keeps UTC MJD,
/// unixtime and the UTC day number on the day the leap second belongs to.
/// Before 1972 the offset drifts (see `utc_pre1972`); before 1961 it is zero.
fn microleapseconds(raw: i64) -> i64 {
    // Before the oldest entry (the 1972-01-01 step) none applies: skip the
    // scan, which the pre-1972 rows of the space-weather table hit on every
    // lookup.
    if raw >= LEAP_SECOND_TABLE[LEAP_SECOND_TABLE.len() - 1].0 {
        for (t, ls) in LEAP_SECOND_TABLE.iter() {
            if raw >= *t {
                return *ls;
            }
        }
    }
    utc_pre1972::raw_to_utc(raw).map_or(0, |(utc, _)| raw - utc)
}

/// TAI − UTC, in microseconds, in effect at the UTC-basis (leap-second-free,
/// unixtime-style) microsecond count `utc`. The new offset applies from
/// 00:00:00 UTC of the day after the leap second.
fn utc_microleapseconds(utc: i64) -> i64 {
    for (t, ls, ls_prev) in leap_entries() {
        if utc >= t - ls_prev {
            return ls;
        }
    }
    utc_pre1972::dat_us(utc).unwrap_or(0)
}

/// Fold leap seconds into a raw count that was built on a UTC basis (i.e. as if
/// leap seconds did not exist), producing the internal continuous-time raw
/// count. Applied when constructing an [`Instant`] from unixtime, a UTC MJD, or
/// a Gregorian date. A UTC-basis value can never land inside an inserted
/// interval: 00:00:00 of the day after a leap second maps to the end of the
/// leap second, not its start.
fn add_leapseconds(utc: i64) -> i64 {
    // Saturating: `utc` may already be pegged at the i64 boundaries (the
    // MJD/unixtime constructors saturate out-of-range inputs)
    utc.saturating_add(utc_microleapseconds(utc))
}

/// [`add_leapseconds`] for a calendar-date constructor, which reports a
/// year beyond the representable range instead of saturating: `None` if the
/// result does not fit.
fn checked_add_leapseconds(utc: i64) -> Option<i64> {
    utc.checked_add(utc_microleapseconds(utc))
}

/// If `raw` falls inside an inserted (leap-second) interval, return the
/// microseconds elapsed since the start of that interval.
fn leap_interval_offset(raw: i64) -> Option<i64> {
    // Only the newest entry at or before `raw` can hold it: each inserted
    // interval ends long before the next one starts. Stopping there spares
    // a scan of the whole table on every calendar conversion.
    match leap_entries().find(|(t, _, _)| raw >= *t) {
        Some((t, ls, ls_prev)) => (raw - t < ls - ls_prev).then_some(raw - t),
        None => utc_pre1972::raw_to_utc(raw).and_then(|(_, offset)| offset),
    }
}

/// If an inserted interval (a leap second, or a positive pre-1972 step) ends
/// at the UTC-basis count `utc` (a 00:00:00 UTC), return the `raw` count at
/// which it starts and its length in microseconds.
pub(super) fn inserted_interval_ending_at(utc: i64) -> Option<(i64, i64)> {
    leap_entries()
        .find(|(t, _, ls_prev)| utc == t - ls_prev)
        .map(|(t, ls, ls_prev)| (t, ls - ls_prev))
        .or_else(|| utc_pre1972::inserted_interval_ending_at(utc))
}

/// TAI − UTC, in seconds, in effect at the given UTC MJD (new offset from
/// 00:00:00 UTC of the day after each leap second; before 1972 the drifting
/// offset of `utc_pre1972`, zero before 1961). Used to route UT1 conversions
/// and the UT1 − UTC interpolation through the continuous UT1 − TAI.
pub(crate) fn tai_minus_utc_at_mjd_utc(mjd_utc: f64) -> f64 {
    // Compare in MJD (as the EOP table lookup does) rather than rounding the
    // query to microseconds, so both switch at exactly the same value.
    for (t, ls, ls_prev) in leap_entries() {
        let boundary = us_to_days(t - ls_prev - Instant::MJD_EPOCH.raw);
        if mjd_utc >= boundary {
            return ls as f64 * 1.0e-6;
        }
    }
    utc_pre1972::dat_seconds(mjd_utc).unwrap_or(0.0)
}

/// Argument, in radians, of the periodic TDB − TT term (Vallado Eq. 3-50):
/// `628.3076 T + 6.2401`, with `T` in Julian centuries of TT from J2000.
/// One revolution per year.
#[inline]
fn tdb_minus_tt_arg(ttc: f64) -> f64 {
    628.3076f64.mul_add(ttc, 6.2401)
}

/// TDB − TT, in seconds, at `ttc` Julian centuries of TT from J2000
/// (Vallado Eq. 3-50: 0.001657 s · sin(628.3076 T + 6.2401), the argument
/// in radians — annual period, mean anomaly of the Earth).
#[inline]
fn tdb_minus_tt_seconds(ttc: f64) -> f64 {
    0.001657 * tdb_minus_tt_arg(ttc).sin()
}

/// MJD of the J2000 epoch (2000-01-01 12:00), in the scale at hand.
const MJD_J2000: f64 = 51_544.5;

/// Round a floating-point number of microseconds to the nearest integer
/// microsecond (halves away from zero).
///
/// Every float → `Instant` / `Duration` conversion goes through this.
/// Truncating instead (`as i64` alone) loses a microsecond whenever the
/// product lands just below the integer, which is common: `0.000249 * 1e6`
/// is `248.99999999999997`. Out-of-range values saturate at the `i64`
/// bounds and NaN maps to 0, as with a plain `as` cast.
#[inline]
pub(crate) fn round_us(us: f64) -> i64 {
    us.round() as i64
}

/// Microseconds as (fractional) 86,400 s days.
#[inline]
pub(crate) fn us_to_days(us: i64) -> f64 {
    us as f64 / 86_400_000_000.0
}

/// Days of 86,400 s as microseconds, rounded to the nearest microsecond.
#[inline]
pub(crate) fn days_to_us(days: f64) -> i64 {
    round_us(days * 86_400_000_000.0)
}

/// Microseconds from 1970-01-01 00:00 to `hour:minute` of the given day
/// since then; `None` on overflow.
fn minute_start_us(day: i64, hour: i32, minute: i32) -> Option<i64> {
    day.checked_mul(US_PER_DAY)?
        .checked_add(hour as i64 * 3_600_000_000 + minute as i64 * 60_000_000)
}

/// Days from 0000-03-01 to 1970-01-01 in the proleptic Gregorian calendar.
const DAYS_0000_03_01_TO_1970: i64 = 719_468;

/// Days in a 400-year Gregorian era.
const DAYS_PER_ERA: i64 = 146_097;

/// Days from 1970-01-01 to the given proleptic Gregorian date (no range
/// checks; `month` in 1..=12). Year 0 is 1 BC (astronomical numbering).
///
/// Howard Hinnant's `days_from_civil`
/// (<https://howardhinnant.github.io/date_algorithms.html>): years are
/// counted from March, so the leap day ends the year, and split into
/// 400-year eras with Euclidean division, so it is exact for every `i32`
/// year (including before −4712, where truncating division is not).
fn unix_day_from_civil(year: i32, month: i32, day: i32) -> i64 {
    let (month, day) = (month as i64, day as i64);
    let y = year as i64 - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400; // [0, 399]
    let mp = (month + 9) % 12; // March = 0 … February = 11
    let doy = (153 * mp + 2) / 5 + day - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * DAYS_PER_ERA + doe - DAYS_0000_03_01_TO_1970
}

/// Proleptic Gregorian `(year, month, day)` of the given day since
/// 1970-01-01 (inverse of [`unix_day_from_civil`]; Hinnant's
/// `civil_from_days`). Exact over the whole range of [`Instant`]: every
/// intermediate is far from overflowing `i64`, and the year of any `i64`
/// microsecond count (±292,278 years) fits in `i32`.
fn civil_from_unix_day(unix_day: i64) -> (i32, i32, i32) {
    let z = unix_day + DAYS_0000_03_01_TO_1970;
    let era = z.div_euclid(DAYS_PER_ERA);
    let doe = z - era * DAYS_PER_ERA; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11], March = 0
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year as i32, month as i32, day as i32)
}

/// A year formatted as in ISO 8601 / RFC 3339: exactly four digits for
/// 0000–9999, otherwise the ISO 8601 expanded form with an explicit sign and
/// at least four digits (`-0001`, `-4716`, `+10000`). `%Y` in
/// [`Instant::strptime`] reads both forms back.
pub(super) struct IsoYear(pub i32);

impl std::fmt::Display for IsoYear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if (0..=9999).contains(&self.0) {
            write!(f, "{:04}", self.0)
        } else {
            write!(f, "{:+05}", self.0)
        }
    }
}

/// Range checks shared by the calendar constructors: month 1–12, day
/// within the month (leap-year aware), hour 0–23, minute 0–59.
fn check_date_hour_minute(year: i32, month: i32, day: i32, hour: i32, minute: i32) -> Result<()> {
    if !(1..=12).contains(&month) {
        return Err(InstantError::InvalidMonth(month));
    }
    if day < 1 || day > days_in_month(year, month) {
        return Err(InstantError::InvalidDay(day));
    }
    if !(0..=23).contains(&hour) {
        return Err(InstantError::InvalidHour(hour));
    }
    if !(0..=59).contains(&minute) {
        return Err(InstantError::InvalidMinute(minute));
    }
    Ok(())
}

impl Instant {
    /// Construct a new Instant from raw microseconds
    ///
    /// # Arguments
    /// * `raw` - TAI microseconds since 1970-01-01 00:00:00 TAI (see
    ///   [`Instant::raw`]; not Unix time)
    ///
    /// # Returns
    /// A new Instant object
    ///
    /// # Example
    ///
    /// ```
    /// use satkit::Instant;
    /// let now = Instant::new(1234567890);
    /// ```
    pub const fn new(raw: i64) -> Self {
        Self { raw }
    }

    /// Construct a new Instant from GPS week and second of week
    ///
    /// # Arguments
    /// * `week` - The GPS week number
    /// * `sow` - The second of week
    ///
    /// # Returns
    /// A new Instant object
    ///
    pub fn from_gps_week_and_second(week: i32, sow: f64) -> Self {
        if sow.is_nan() {
            return Self::INVALID;
        }
        // Saturating: an absurd week count clamps instead of overflowing
        // (which would panic in debug builds and wrap in release)
        let raw = (week as i64)
            .saturating_mul(604_800_000_000)
            .saturating_add(round_us(sow * 1.0e6))
            .saturating_add(Self::GPS_EPOCH.raw);
        Self { raw }
    }

    /// Construct a new Instant from Unix time
    ///
    /// # Arguments
    /// * `unixtime` - The Unix time in seconds
    ///
    /// # Returns
    /// A new Instant object representing the input Unix time
    ///
    /// # Note:
    /// Unixtime is the number of non-leap seconds since Jan 1 1970 00:00:00 UTC
    /// (Leap seconds are ignored!!)
    ///
    /// The value is rounded to the nearest microsecond. NaN gives
    /// [`Instant::INVALID`].
    pub fn from_unixtime(unixtime: f64) -> Self {
        if unixtime.is_nan() {
            return Self::INVALID;
        }
        Self::from_unixtime_microseconds(round_us(unixtime * 1.0e6))
    }

    /// Construct an Instant from Unix time in integer microseconds (exact)
    ///
    /// # Arguments
    /// * `us` - Non-leap microseconds since 1970-01-01 00:00:00 UTC
    ///
    /// # Note
    /// Like [`Self::from_unixtime`], leap seconds are not counted, so a
    /// leap second itself (`23:59:60.x`) has no Unix-time representation.
    pub fn from_unixtime_microseconds(us: i64) -> Self {
        // Unix time is the UTC-basis count (it ignores leap seconds and the
        // pre-1972 offsets); fold TAI − UTC in.
        Self {
            raw: add_leapseconds(us),
        }
    }

    /// Unix time in integer microseconds (exact)
    ///
    /// Non-leap microseconds since 1970-01-01 00:00:00 UTC; inside a leap
    /// second this repeats the last second of the day (`23:59:59.x`), like
    /// [`Self::as_unixtime`]. Inverse of [`Self::from_unixtime_microseconds`]
    /// everywhere else.
    pub fn as_unixtime_microseconds(&self) -> i64 {
        // Subtract TAI − UTC since unixtime ignores it
        self.raw.saturating_sub(microleapseconds(self.raw))
    }

    /// Convert Instant to Unix time
    ///
    /// # Returns
    /// The Unix time in seconds (since 1970-01-01 00:00:00 UTC)
    ///
    /// # Note
    /// Unixtime is the number of non-leap seconds since
    /// 1970-01-01 00:00:00 UTC.
    ///
    /// The result is the `f64` nearest the exact (whole-microsecond) value,
    /// so `from_unixtime(1678014225.453).as_unixtime()` is `1678014225.453`.
    /// NaN for [`Instant::INVALID`].
    pub fn as_unixtime(&self) -> f64 {
        if !self.is_valid() {
            return f64::NAN;
        }
        // Divide rather than multiply by 1.0e-6: the microsecond count and
        // 1.0e6 are both exact in f64, so the quotient is correctly rounded,
        // while 1.0e-6 is not exact and the product can be one ulp off
        // (1678014225.453 came back as 1678014225.4529998)
        self.as_unixtime_microseconds() as f64 / 1.0e6
    }

    /// J2000 epoch is 2000-01-01 12:00:00 TT
    /// TT (Terrestrial Time) is 32.184 seconds ahead of TAI
    pub const J2000: Self = Self {
        raw: 946727967816000,
    };

    /// Unix epoch is 1970-01-01 00:00:00 UTC. TAI − UTC was 8.000082 s then
    /// (pre-1972 UTC), so its `raw` is 8,000,082 µs, not zero.
    pub const UNIX_EPOCH: Self = Self { raw: 8_000_082 };

    /// GPS epoch is 1980-01-06 00:00:00 UTC
    pub const GPS_EPOCH: Self = Self {
        raw: 315964819000000,
    };

    /// The invalid instant: what the floating-point constructors return
    /// for NaN, and what [`TimeScale::Invalid`] maps to.
    ///
    /// It is the lowest representable value (`raw == i64::MIN`), so it
    /// sorts before every other instant, and it is also where subtraction
    /// saturates: a time that underflowed the range is invalid too. Its
    /// floating-point conversions (MJD, JD, Unix time) are NaN; its calendar
    /// date is a meaningless one in the year −290308. Test for it with
    /// [`Self::is_valid`].
    pub const INVALID: Self = Self { raw: i64::MIN };

    /// `false` for [`Instant::INVALID`], `true` for every other instant.
    ///
    /// # Example
    ///
    /// ```
    /// use satkit::Instant;
    /// assert!(Instant::J2000.is_valid());
    /// assert!(!Instant::from_unixtime(f64::NAN).is_valid());
    /// assert!(Instant::from_unixtime(f64::NAN).as_mjd_utc().is_nan());
    /// ```
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.raw != i64::MIN
    }

    /// Modified Julian day epoch is
    /// 1858-11-17 00:00:00 UTC
    ///
    /// satkit takes TAI − UTC = 0 before 1961, so this is also 1858-11-17
    /// 00:00:00 TAI, and its `raw` (−40587 days) doubles as the UTC-basis
    /// (unixtime-style) microsecond count of MJD 0 in the UTC conversions.
    pub const MJD_EPOCH: Self = Self {
        raw: -3506716800000000,
    };

    /// Return the day of the week
    /// 0 = Sunday, 1 = Monday, ..., 6 = Saturday
    ///
    /// The weekday of the UTC calendar date (the one [`Self::as_datetime`]
    /// returns), computed from the integer UTC day number, so it is exact
    /// to the last microsecond of the day, inside a leap second, and for
    /// any date. A floating-point Julian Date, which resolves only ~40 µs,
    /// would roll over to the next weekday up to ~40 µs early.
    pub fn day_of_week(&self) -> super::Weekday {
        // MJD 0 (1858-11-17) was a Wednesday; `rem_euclid` keeps dates
        // before it in 0..=6 too, so the conversion never fails
        super::Weekday::try_from((self.utc_day_number() + 3).rem_euclid(7) as i32)
            .unwrap_or(super::Weekday::Invalid)
    }

    /// As Modified Julian Date (UTC)
    /// Days since 1858-11-17 00:00:00 UTC
    /// where each day is 86,400 seconds
    /// (no leap seconds)
    #[deprecated(note = "Use as_mjd_utc() for explicit scale, or as_mjd_with_scale()")]
    pub fn as_mjd(&self) -> f64 {
        self.as_mjd_utc()
    }

    /// As Modified Julian Date (UTC)
    /// Days since 1858-11-17 00:00:00 UTC
    /// where each day is 86,400 seconds
    /// (no leap seconds)
    pub fn as_mjd_utc(&self) -> f64 {
        self.as_mjd_with_scale(TimeScale::UTC)
    }

    /// UTC calendar day as an integer Modified Julian Day number.
    /// Same leap-second convention as `as_mjd_utc`, but integer arithmetic only.
    /// Saturating, like `as_mjd_utc`: extreme instants (e.g. a saturated
    /// `from_mjd_utc(1e20)`) peg at the ends of the range instead of
    /// overflowing (a panic in debug builds, a wrap in release).
    pub(crate) fn utc_day_number(&self) -> i64 {
        self.tai_mjd_us()
            .saturating_sub(microleapseconds(self.raw))
            .div_euclid(US_PER_DAY)
    }

    /// Create Instant from Modified Julian Date (UTC)
    ///
    /// # Arguments
    /// * `mjd` - Modified Julian Date (UTC)
    ///
    /// # Returns
    /// A new Instant object representing the given MJD
    #[deprecated(note = "Use from_mjd_utc() for explicit scale, or from_mjd_with_scale()")]
    pub fn from_mjd(mjd: f64) -> Self {
        Self::from_mjd_utc(mjd)
    }

    /// Create Instant from Modified Julian Date (UTC)
    ///
    /// # Arguments
    /// * `mjd` - Modified Julian Date (UTC)
    ///
    /// # Returns
    /// A new Instant object representing the given MJD
    pub fn from_mjd_utc(mjd: f64) -> Self {
        Self::from_mjd_with_scale(mjd, TimeScale::UTC)
    }

    /// Create Instant from Julian Date (UTC)
    ///
    /// # Arguments
    /// * `jd` - Julian Date (UTC)
    ///
    /// # Returns
    /// A new Instant object representing the given JD
    #[deprecated(note = "Use from_jd_utc() for explicit scale, or from_jd_with_scale()")]
    pub fn from_jd(jd: f64) -> Self {
        Self::from_jd_utc(jd)
    }

    /// Create Instant from Julian Date (UTC)
    ///
    /// # Arguments
    /// * `jd` - Julian Date (UTC)
    ///
    /// # Returns
    /// A new Instant object representing the given JD
    pub fn from_jd_utc(jd: f64) -> Self {
        Self::from_mjd_utc(jd - 2400000.5)
    }

    /// Create Instant from Julian Date with given time scale
    /// (UTC, TAI, TT, UT1, GPS)
    /// Days since 4713 BC January 1, 12:00 UTC
    ///
    /// # Arguments
    /// * `jd` - Julian Date
    /// * `scale` - The time scale to use
    ///
    /// # Returns
    /// A new Instant object representing the given JD at given time scale
    pub fn from_jd_with_scale(jd: f64, scale: TimeScale) -> Self {
        Self::from_mjd_with_scale(jd - 2400000.5, scale)
    }

    /// Construct an instant from a given Modified Julian Date
    /// and time scale
    ///
    /// # Arguments
    /// * `mjd` - The Modified Julian Date
    /// * `scale` - The time scale to use
    ///
    /// # Returns
    /// A new Instant object representing the given MJD at given time scale;
    /// [`Instant::INVALID`] if `mjd` is NaN
    pub fn from_mjd_with_scale(mjd: f64, scale: TimeScale) -> Self {
        // NaN would otherwise round to 0, i.e. 1858-11-17
        if mjd.is_nan() {
            return Self::INVALID;
        }
        // Rounded to the nearest microsecond. The float-to-i64 conversion
        // saturates for out-of-range MJD values, and the epoch-offset
        // additions below saturate as well.
        Self::from_mjd_us_with_scale(days_to_us(mjd), scale)
    }

    /// The instant whose Modified Julian Date in `scale` is `mjd_us`
    /// microseconds past MJD 0 (1858-11-17 00:00:00 in that scale).
    ///
    /// Exact for the uniform scales (TAI, TT, GPS) and UTC; for UT1 and TDB
    /// the scale offset is evaluated in floating point and rounded to the
    /// nearest microsecond.
    pub(crate) fn from_mjd_us_with_scale(mjd_us: i64, scale: TimeScale) -> Self {
        let base = mjd_us.saturating_add(Self::MJD_EPOCH.raw);
        let raw = match scale {
            TimeScale::UTC => add_leapseconds(base),
            TimeScale::TAI => base,
            TimeScale::TT => base.saturating_sub(32_184_000),
            // GPS = TAI - 19 seconds
            TimeScale::GPS => base.saturating_add(19_000_000),
            TimeScale::UT1 => {
                // Go through UT1 − TAI, which is continuous across leap
                // seconds and the pre-1972 UTC steps (UT1 − UTC is not; the
                // EOP lookup interpolates UT1 − TAI and adds back the
                // TAI − UTC of the query). The EOP table is indexed by UTC,
                // so it is evaluated at the UT1 value itself; |UT1 − UTC| < 0.9 s
                // and UT1 − TAI changes by ~ns over that span, so the
                // approximation is exact for practical purposes, including
                // inside a leap second.
                let mjd = us_to_days(mjd_us);
                let dut1 = crate::earth_orientation_params::eop_from_mjd_utc_or_zero(mjd)[0];
                let ut1_minus_tai = dut1 - tai_minus_utc_at_mjd_utc(mjd);
                base.saturating_sub(round_us(ut1_minus_tai * 1.0e6))
            }
            TimeScale::TDB => {
                // Inverse of the TT -> TDB series in `as_mjd_with_scale`.
                // The periodic term is evaluated at TDB instead of TT; the
                // two differ by < 2 ms, which moves the term by ~1e-13 s.
                let ttc = (us_to_days(mjd_us) - MJD_J2000) / 36525.0;
                base.saturating_sub(32_184_000)
                    .saturating_sub(round_us(tdb_minus_tt_seconds(ttc) * 1.0e6))
            }
            TimeScale::Invalid => return Self::INVALID,
        };
        Self { raw }
    }

    /// As Julian Date (UTC)
    /// Days since 4713 BC January 1, 12:00 UTC
    /// where each day is 86,400 seconds
    /// (no leap seconds)
    #[deprecated(note = "Use as_jd_utc() for explicit scale, or as_jd_with_scale()")]
    #[allow(deprecated)]
    pub fn as_jd(&self) -> f64 {
        self.as_mjd() + 2400000.5
    }

    /// As Julian Date (UTC)
    /// Days since 4713 BC January 1, 12:00 UTC
    /// where each day is 86,400 seconds
    /// (no leap seconds)
    pub fn as_jd_utc(&self) -> f64 {
        self.as_mjd_utc() + 2400000.5
    }

    /// As Julian Date with given time scale
    /// Days since 4713 BC January 1, 12:00 UTC
    ///
    /// # Arguments
    /// * `scale` - The time scale to use
    ///
    /// # Returns
    /// The Julian Date in the given time scale
    ///
    pub fn as_jd_with_scale(&self, scale: TimeScale) -> f64 {
        self.as_mjd_with_scale(scale) + 2400000.5
    }

    /// Add given floating-point number of days to Instant instance,
    /// and return new instance representing new time.
    ///
    /// Days are defined in this case to have exactly 86400.0 seconds
    /// In other words, this will ignore leap seconds and the integer
    /// part of the floating point will increment the number of days and
    /// the decimal part will increment the fractions of a day.
    ///
    /// So, for example, adding 1.0 to a day with a leap second will
    /// increment by a full day
    ///
    /// # Arguments
    /// * `days` - The number of days to add
    ///
    /// # Returns
    /// A new Instant object representing the new time;
    /// [`Instant::INVALID`] if `days` is NaN
    ///
    pub fn add_utc_days(&self, days: f64) -> Self {
        // NaN would otherwise round to 0 days and return `self` unchanged
        if days.is_nan() || !self.is_valid() {
            return Self::INVALID;
        }
        // On the UTC (leap-second-free) basis, in integer microseconds; the
        // day count is rounded to the nearest microsecond.
        let utc = self.raw.saturating_sub(microleapseconds(self.raw));
        Self {
            raw: add_leapseconds(utc.saturating_add(days_to_us(days))),
        }
    }

    /// As Modified Julian Date with given time scale
    /// Days since 1858-11-17 00:00:00 UTC
    ///
    /// # Arguments
    /// * `scale` - The time scale to use
    ///
    /// # Returns
    /// The Modified Julian Date in the given time scale; NaN for
    /// [`Instant::INVALID`]
    ///
    pub fn as_mjd_with_scale(&self, scale: TimeScale) -> f64 {
        if !self.is_valid() {
            return f64::NAN;
        }
        match scale {
            TimeScale::UTC => {
                us_to_days(self.tai_mjd_us().saturating_sub(microleapseconds(self.raw)))
            }
            TimeScale::TT => us_to_days(self.tai_mjd_us().saturating_add(32_184_000)),
            TimeScale::UT1 => {
                // UT1 = UTC + (UT1 − UTC), except that inside a leap second
                // (or a positive pre-1972 step) the UTC MJD repeats the last
                // second(s) of the day while UT1 keeps running. Using the
                // TAI − UTC of the UTC *day* (rather than of `raw`) makes this
                // UT1 = TAI + (UT1 − TAI), continuous through the step, since
                // the EOP lookup interpolates UT1 − TAI; elsewhere it is the
                // plain UTC MJD plus UT1 − UTC.
                //
                // Without an EOP value (no table, or before its first row)
                // UT1 − UTC is taken as 0, so UT1 is UTC and repeats UTC's
                // steps: it steps back at 00:00 after each leap second or
                // positive pre-1972 step and is not invertible inside the
                // inserted interval (as ERFA `utcut1` with dut1 = 0).
                let mjd_utc = self.as_mjd_utc();
                let dut1 = crate::earth_orientation_params::eop_from_mjd_utc_or_zero(mjd_utc)[0];
                let utc = self.raw.saturating_sub(microleapseconds(self.raw));
                let mjd_utc_day_basis =
                    us_to_days(self.tai_mjd_us().saturating_sub(utc_microleapseconds(utc)));
                mjd_utc_day_basis + dut1 / 86_400.0
            }
            TimeScale::TAI => us_to_days(self.tai_mjd_us()),
            // GPS = TAI - 19 seconds
            TimeScale::GPS => us_to_days(self.tai_mjd_us().saturating_sub(19_000_000)),
            TimeScale::TDB => {
                let (day, frac) = self.mjd_tdb_split();
                day as f64 + frac
            }
            // Return NaN rather than 0.0 (a perfectly valid MJD, 1858-11-17) so
            // that using an Invalid time scale visibly poisons downstream math
            // instead of silently producing a plausible date.
            TimeScale::Invalid => f64::NAN,
        }
    }

    /// TAI microseconds past MJD 0 (1858-11-17 00:00:00 TAI). Saturating:
    /// raw values near the i64 boundaries (e.g. saturated extreme
    /// constructions, [`Self::INVALID`]) would overflow a plain subtraction,
    /// which panics in debug builds.
    #[inline]
    fn tai_mjd_us(&self) -> i64 {
        self.raw.saturating_sub(Self::MJD_EPOCH.raw)
    }

    /// TDB as an integer Modified Julian Day and a fraction of that day.
    ///
    /// `day as f64 + frac` is [`Self::as_mjd_with_scale`] with
    /// [`TimeScale::TDB`]; kept apart, the fraction carries the full f64
    /// precision (sub-nanosecond), where a single-f64 MJD resolves ~1 µs and
    /// a Julian Date ~40 µs. `frac` is in [0, 1) up to the ±1.7 ms TDB − TT
    /// term, which can push it just outside.
    #[inline]
    pub(crate) fn mjd_tdb_split(&self) -> (i64, f64) {
        let tt_us = self.tai_mjd_us().saturating_add(32_184_000);
        let day = tt_us.div_euclid(US_PER_DAY);
        // Reciprocal multiplies rather than divides: this runs for every
        // ephemeris query, and the chained divisions cost more than the sine
        let frac_tt = (tt_us - day * US_PER_DAY) as f64 * (1.0 / US_PER_DAY as f64);
        let ttc = ((day as f64 - MJD_J2000) + frac_tt) * (1.0 / 36525.0);
        (
            day,
            (0.001657 / 86_400.0f64).mul_add(tdb_minus_tt_arg(ttc).sin(), frac_tt),
        )
    }

    /// Return the Gregorian date and time
    ///
    /// # Returns
    /// (year, month, day, hour, minute, second), UTC
    ///
    /// `second` is the `f64` nearest the exact number of microseconds (a
    /// time built with 45.453 s reads back as 45.453), so
    /// passing it back to [`Self::from_datetime`] (which rounds to the
    /// nearest microsecond) reproduces the instant exactly from 1972 on and
    /// before 1961. From 1961 to 1971 it is within 1 µs: a pre-1972 UTC
    /// second is slightly longer than an SI second, so about one TAI
    /// microsecond in (3–8)×10⁷ has no UTC label of its own and reads back
    /// as its neighbour (see the `utc_pre1972` module).
    pub fn as_datetime(&self) -> (i32, i32, i32, i32, i32, f64) {
        let (year, month, day, hour, minute, second_us) = self.as_datetime_us();
        // Divided, not multiplied by 1.0e-6, so that it is correctly rounded
        // (see `as_unixtime`)
        (year, month, day, hour, minute, second_us as f64 / 1.0e6)
    }

    /// Gregorian UTC date and time with the seconds as integer microseconds:
    /// `(year, month, day, hour, minute, microsecond of the minute)`.
    ///
    /// The microsecond of the minute is in `[0, 60_000_000)`, except inside
    /// an inserted interval (`23:59:60.x`; up to `61_422_817` for the
    /// 1.422818 s pre-1972 step at 1961-01-01).
    pub(crate) fn as_datetime_us(&self) -> (i32, i32, i32, i32, i32, i64) {
        // UTC-basis (leap-second-free) microseconds since the Unix epoch.
        // Inside a leap second this repeats 23:59:59.x of the same day; the
        // label is patched to 23:59:60.x below. Euclidean division keeps the
        // time of day in [0, 86400 s) for instants before 1970.
        let utc = self.raw.saturating_sub(microleapseconds(self.raw));
        let unix_day = utc.div_euclid(86_400_000_000);
        let utc_usec_of_day = utc.rem_euclid(86_400_000_000);

        let mut hour = utc_usec_of_day / 3_600_000_000;
        let mut minute = (utc_usec_of_day % 3_600_000_000) / 60_000_000;
        let mut second_us = utc_usec_of_day % 60_000_000;

        // Inside an inserted interval: label as 23:59:60.x (up to
        // 23:59:61.422817 for the 1.422818 s step at 1961-01-01; see
        // utc_pre1972)
        if let Some(offset) = leap_interval_offset(self.raw) {
            hour = 23;
            minute = 59;
            second_us = 60_000_000 + offset;
        }

        let (year, month, day) = civil_from_unix_day(unix_day);
        (year, month, day, hour as i32, minute as i32, second_us)
    }

    /// Return the Gregorian date and time in the given time scale
    ///
    /// The inverse of [`Self::from_datetime_with_scale`]. For
    /// [`TimeScale::UTC`] this is [`Self::as_datetime`], leap seconds
    /// included. The uniform scales (TAI, TT, GPS) have no leap seconds, so
    /// their second is in `[0, 60)`; their labels are exact. UT1 and TDB are
    /// offset from TAI in floating point, rounded to the nearest microsecond.
    /// [`TimeScale::Invalid`] gives the labels of [`Self::INVALID`] in UTC.
    ///
    /// # Returns
    /// (year, month, day, hour, minute, second) in `scale`
    pub fn as_datetime_with_scale(&self, scale: TimeScale) -> (i32, i32, i32, i32, i32, f64) {
        // Microseconds of the label past MJD 0 in `scale`
        let mjd_us = match scale {
            TimeScale::UTC => return self.as_datetime(),
            TimeScale::Invalid => return Self::INVALID.as_datetime(),
            TimeScale::TAI => self.tai_mjd_us(),
            TimeScale::TT => self.tai_mjd_us().saturating_add(32_184_000),
            // GPS = TAI - 19 seconds
            TimeScale::GPS => self.tai_mjd_us().saturating_sub(19_000_000),
            TimeScale::UT1 => {
                // As in `as_mjd_with_scale`, in integer microseconds
                let dut1 =
                    crate::earth_orientation_params::eop_from_mjd_utc_or_zero(self.as_mjd_utc())[0];
                let utc = self.raw.saturating_sub(microleapseconds(self.raw));
                self.tai_mjd_us()
                    .saturating_sub(utc_microleapseconds(utc))
                    .saturating_add(round_us(dut1 * 1.0e6))
            }
            TimeScale::TDB => {
                let (day, frac) = self.mjd_tdb_split();
                day.saturating_mul(US_PER_DAY)
                    .saturating_add(round_us(frac * US_PER_DAY as f64))
            }
        };
        // 1970-01-01 is MJD 40587
        let unix_day = mjd_us.div_euclid(US_PER_DAY) - 40_587;
        let us_of_day = mjd_us.rem_euclid(US_PER_DAY);
        let (year, month, day) = civil_from_unix_day(unix_day);
        (
            year,
            month,
            day,
            (us_of_day / 3_600_000_000) as i32,
            ((us_of_day % 3_600_000_000) / 60_000_000) as i32,
            (us_of_day % 60_000_000) as f64 / 1.0e6,
        )
    }

    /// Construct an instant from a given UTC date
    ///
    /// # Arguments
    /// * `year` - The year
    /// * `month` - The month
    /// * `day` - The day
    ///
    /// # Returns
    /// A new Instant object representing the given date
    pub fn from_date(year: i32, month: i32, day: i32) -> Result<Self> {
        Self::from_datetime(year, month, day, 0, 0, 0.0)
    }

    /// Return the day of the year (1-based, Gregorian); leap-year aware.
    ///
    /// # Returns
    /// The day of the year (1-based, Gregorian); leap-year aware.
    ///
    /// # Notes:
    ///
    /// * Gregorian Jan 1 = 1
    ///
    /// # Example
    ///
    /// ```rust
    /// // Examples checked against google query
    ///
    /// let thedate = satkit::Instant::from_date(2023, 1, 1).unwrap();
    /// assert_eq!(thedate.day_of_year(), 1);
    ///
    /// let thedate = satkit::Instant::from_date(2025, 8, 16).unwrap();
    /// assert_eq!(thedate.day_of_year(), 228);
    /// ```
    pub fn day_of_year(&self) -> u32 {
        let (y, m, d, _, _, _) = self.as_datetime();
        (d + (1..m).map(|mm| days_in_month(y, mm)).sum::<i32>()) as u32
    }

    /// Convenience alias for `from_datetime`
    ///
    /// Construct an instant from a given Gregorian UTC date and time
    ///
    /// # Arguments
    /// * `year` - The year
    /// * `month` - The month (1-12)
    /// * `day` - The day (1-31)
    /// * `hour` - The hour (0-23)
    /// * `minute` - The minute (0-59)
    /// * `second` - The second (0.0-60.0)
    ///
    /// # Returns
    /// A new Instant object representing the given date and time, or error if invalid
    pub fn utc(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> Result<Self> {
        Self::from_datetime(year, month, day, hour, minute, second)
    }

    /// Construct an instant from a given Gregorian UTC date and time
    ///
    /// # Arguments
    /// * `year` - The year
    /// * `month` - The month
    /// * `day` - The day
    /// * `hour` - The hour
    /// * `minute` - The minute
    /// * `second` - The second, rounded to the nearest microsecond
    ///
    /// # Returns
    /// A new Instant object representing the given date and time, or error if invalid
    /// or error if the month, day, hour, minute, or second are out of bounds
    ///
    /// # Leap seconds
    /// `second` in `[60, 61)` is accepted only as the label of a real UTC leap
    /// second, e.g. `2016-12-31 23:59:60.5`, and is otherwise an error. Before
    /// 1972 the positive UTC steps are labelled the same way: 0.1 s (e.g.
    /// `1963-10-31 23:59:60.05`), 0.107758 s on 1971-12-31, and 1.422818 s on
    /// 1960-12-31 (`[60, 61.422818)`).
    ///
    /// # Pre-1972 UTC
    /// From 1961 to 1972 TAI − UTC drifted ("rubber seconds") and stepped by
    /// fractions of a second; it is evaluated at the label, as in ERFA `dat`
    /// and `utctai`. UTC stepped back on 1961-08-01 (0.05 s) and 1968-02-01
    /// (0.1 s), so the last 0.05 s / 0.1 s of labels on the preceding days
    /// never occurred; they are accepted and, as in ERFA, land on the same
    /// instants as the first 0.05 s / 0.1 s of the next day. Before 1961,
    /// TAI − UTC is taken as 0.
    ///
    /// # Rounding
    /// `second` is rounded to the nearest microsecond. A `second` that rounds
    /// up to the end of its minute (e.g. `59.9999997`) is the start of the
    /// next minute, or the start of the inserted interval where one follows;
    /// one that rounds up to the end of an inserted interval is the next
    /// day's 00:00:00.
    pub fn from_datetime(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> Result<Self> {
        // Ordinary leap seconds allow [60, 61); the longest inserted
        // interval, the 1.422818 s step at 1961-01-01, allows up to
        // 61.422818. `from_datetime_us` checks which.
        if !(0.0..62.0).contains(&second) {
            return Err(InstantError::InvalidSecondF(second));
        }
        let second_us = round_us(second * 1.0e6);
        let r = Self::from_datetime_us(year, month, day, hour, minute, second_us);
        if r.is_err() && second_us as f64 > second * 1.0e6 {
            // Rounding up carried a valid label past the end of its minute
            // (or of its leap second), e.g. 59.9999997 on a minute with no
            // leap second: the result is 1 µs after the rounded-down label.
            if let Ok(t) = Self::from_datetime_us(year, month, day, hour, minute, second_us - 1) {
                return Ok(t + super::Duration::from_microseconds(1));
            }
        }
        r
    }

    /// Construct an instant from a Gregorian UTC date and time with the
    /// seconds given as integer microseconds of the minute (exact).
    ///
    /// `second_us` of `60_000_000` or more is accepted only as the label of
    /// an inserted interval: a UTC leap second or a positive pre-1972 step
    /// (see [`Self::from_datetime`]).
    pub(crate) fn from_datetime_us(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second_us: i64,
    ) -> Result<Self> {
        check_date_hour_minute(year, month, day, hour, minute)?;
        if !(0..62_000_000).contains(&second_us) {
            return Err(InstantError::InvalidSecondF(second_us as f64 * 1.0e-6));
        }

        // A leap-second label 23:59:60.x is built as the start of the next
        // minute (i.e. 00:00:00 of the next day, on the UTC basis) plus an
        // offset into the inserted interval; everything else directly.
        let check_leapsecond = second_us >= 60_000_000;
        let (minute_us, leap_offset) = if check_leapsecond {
            (60_000_000, second_us - 60_000_000)
        } else {
            (second_us, 0)
        };

        // Checked: an extreme year overflows the i64 microsecond count
        // (panicking in debug builds, silently wrapping in release)
        let utc = minute_start_us(unix_day_from_civil(year, month, day), hour, minute)
            .and_then(|v| v.checked_add(minute_us))
            .ok_or(InstantError::InvalidYear(year))?;

        if check_leapsecond {
            // Valid only if `utc` is the 00:00:00 UTC at which an inserted
            // interval ends and the offset lies inside that interval
            return inserted_interval_ending_at(utc)
                .filter(|(_, len)| leap_offset < *len)
                .map(|(t, _)| Self {
                    raw: t + leap_offset,
                })
                .ok_or(InstantError::InvalidLeapSecond);
        }

        let raw = checked_add_leapseconds(utc).ok_or(InstantError::InvalidYear(year))?;
        Ok(Self { raw })
    }

    /// Construct an instant from a local Gregorian date and time `offset_us`
    /// microseconds ahead of UTC (the `+HH:MM` of RFC 3339 / ISO 8601),
    /// with the seconds as integer microseconds of the minute.
    ///
    /// The offset shifts the *label*: `2017-01-01T00:30:00+01:00` is
    /// `2016-12-31T23:30:00Z` although a leap second lies between the two
    /// labels. Applying it as an elapsed-time `Duration` instead would be
    /// 1 s off across a leap second. A leap-second label in local time
    /// (`00:59:60+01:00`) maps to the UTC leap second.
    pub(crate) fn from_local_datetime_us(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second_us: i64,
        offset_us: i64,
    ) -> Result<Self> {
        if offset_us == 0 {
            return Self::from_datetime_us(year, month, day, hour, minute, second_us);
        }
        check_date_hour_minute(year, month, day, hour, minute)?;
        if !(0..62_000_000).contains(&second_us) {
            return Err(InstantError::InvalidSecondF(second_us as f64 * 1.0e-6));
        }
        // Start of the local minute, shifted to UTC on the label basis
        let minute_start = minute_start_us(unix_day_from_civil(year, month, day), hour, minute)
            .and_then(|v| v.checked_sub(offset_us))
            .ok_or(InstantError::InvalidYear(year))?;
        if second_us < 60_000_000 {
            // An ordinary label: the UTC label is on the leap-second-free
            // (Unix) basis, which `add_leapseconds` maps to the instant.
            return minute_start
                .checked_add(second_us)
                .and_then(checked_add_leapseconds)
                .map(|raw| Self { raw })
                .ok_or(InstantError::InvalidYear(year));
        }
        // A leap-second label (`00:59:60.x+01:00`): rebuild the UTC minute
        // and keep the seconds, which `from_datetime_us` validates against
        // the leap-second table. Only whole-minute offsets can land there.
        if minute_start.rem_euclid(60_000_000) != 0 {
            return Err(InstantError::InvalidLeapSecond);
        }
        let unix_day = minute_start.div_euclid(86_400_000_000);
        let min_of_day = minute_start.rem_euclid(86_400_000_000) / 60_000_000;
        let (y, mo, d) = civil_from_unix_day(unix_day);
        Self::from_datetime_us(
            y,
            mo,
            d,
            (min_of_day / 60) as i32,
            (min_of_day % 60) as i32,
            second_us,
        )
    }

    /// Construct an instant from a given Gregorian date and time interpreted
    /// in the specified time scale
    ///
    /// For `TimeScale::UTC` this is identical to [`Self::from_datetime`],
    /// including leap-second handling.  For the uniform (non-leap-second) time
    /// scales the Gregorian components are interpreted directly in that scale.
    ///
    /// # Arguments
    /// * `year` - The year
    /// * `month` - The month
    /// * `day` - The day
    /// * `hour` - The hour
    /// * `minute` - The minute
    /// * `second` - The second, rounded to the nearest microsecond
    /// * `scale` - The time scale in which the components are expressed
    ///
    /// # Returns
    /// A new Instant object representing the given date and time, or error if invalid
    pub fn from_datetime_with_scale(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        scale: TimeScale,
    ) -> Result<Self> {
        // UTC preserves the exact existing behavior, including leap-second handling
        if scale == TimeScale::UTC {
            return Self::from_datetime(year, month, day, hour, minute, second);
        }

        // Bounds checking on input.  Uniform time scales have no leap seconds,
        // so the second must be in [0, 60).
        check_date_hour_minute(year, month, day, hour, minute)?;
        if !(0.0..60.0).contains(&second) {
            return Err(InstantError::InvalidSecondF(second));
        }

        // Microseconds of the label past MJD 0 in `scale`, in integers so
        // that TAI / TT / GPS labels are exact (a single-f64 MJD resolves
        // only ~1 µs). 1970-01-01 is MJD 40587.
        let mjd_us = minute_start_us(unix_day_from_civil(year, month, day) + 40_587, hour, minute)
            .and_then(|v| v.checked_add(round_us(second * 1.0e6)))
            .ok_or(InstantError::InvalidYear(year))?;

        Ok(Self::from_mjd_us_with_scale(mjd_us, scale))
    }

    /// Current time
    ///
    /// # Returns
    /// The current time as an Instant object
    ///
    /// # Example
    ///
    /// ```
    /// use satkit::Instant;
    /// let now = Instant::now();
    /// ```
    ///
    pub fn now() -> Self {
        // A system clock set before 1970 gives an error holding the
        // (positive) time to the epoch; it used to panic on `unwrap`
        let us = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => i64::try_from(d.as_micros()).unwrap_or(i64::MAX),
            Err(e) => i64::try_from(e.duration().as_micros()).map_or(i64::MIN, |us| -us),
        };
        Self::from_unixtime_microseconds(us)
    }
}

impl std::fmt::Display for Instant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Same as `as_rfc3339`
        f.write_str(&self.as_rfc3339())
    }
}

impl std::fmt::Debug for Instant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The full microsecond resolution, so that two instants that
        // differ print differently (in a failed `assert_eq!`, say)
        if self.is_valid() {
            write!(f, "Instant({})", self.as_rfc3339())
        } else {
            f.write_str("Instant(INVALID)")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Probe counts around every leap-second and pre-1972 step, plus a sweep
    /// from 1950 to 2040 and the ends of the range.
    fn probes() -> Vec<i64> {
        let mut p: Vec<i64> = Vec::new();
        for (t, ls, ls_prev) in leap_entries() {
            for edge in [t, t + (ls - ls_prev), t - ls_prev] {
                p.extend(edge - 2..=edge + 2);
            }
        }
        let (mut raw, stop) = (-631_152_000_000_000_i64, 2_208_988_800_000_000_i64);
        while raw < stop {
            p.push(raw);
            raw += 987_654_321_011;
        }
        p.extend([i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX]);
        p
    }

    /// The shortcuts in `microleapseconds` (skip the table before 1972) and
    /// `leap_interval_offset` (stop at the first entry at or before `raw`)
    /// return what a scan of the whole table returns.
    #[test]
    fn leap_lookups_match_full_scan() {
        fn micro_scan(raw: i64) -> i64 {
            for (t, ls) in LEAP_SECOND_TABLE.iter() {
                if raw >= *t {
                    return *ls;
                }
            }
            utc_pre1972::raw_to_utc(raw).map_or(0, |(utc, _)| raw - utc)
        }
        fn offset_scan(raw: i64) -> Option<i64> {
            leap_entries()
                .find(|(t, ls, ls_prev)| raw >= *t && raw - *t < ls - ls_prev)
                .map(|(t, _, _)| raw - t)
                .or_else(|| utc_pre1972::raw_to_utc(raw).and_then(|(_, offset)| offset))
        }
        for raw in probes() {
            assert_eq!(microleapseconds(raw), micro_scan(raw), "raw {raw}");
            assert_eq!(leap_interval_offset(raw), offset_scan(raw), "raw {raw}");
        }
    }
}
