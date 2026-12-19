/// Structure representing a duration in time
/// This can be used to add or subtract times from
/// an `Instant` object.
///
/// Duration is represented natively in microseconds. The floating-point
/// constructors (`from_seconds`, `from_days`, ...) round to the nearest
/// microsecond. The range is about ±292,000 years; `+` and `-` saturate at
/// its ends (never panic, never wrap) and [`checked_add`](Self::checked_add) /
/// [`checked_sub`](Self::checked_sub) return `None` instead.
///
/// A NaN passed to a floating-point constructor (or to `*` / `/`) gives a
/// zero duration and an infinity saturates; a duration has no invalid
/// value, so check untrusted floats with `is_finite()` first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Duration {
    pub usec: i64,
}

impl Duration {
    /// Create a new duration object
    ///
    /// # Arguments
    /// * `usec` - The duration in microseconds
    ///
    /// # Returns
    /// A new `Duration` object
    pub const fn new(usec: i64) -> Self {
        Self { usec }
    }

    /// Create a new duration object from seconds
    ///
    /// # Arguments
    /// * `seconds` - The duration in seconds
    ///
    /// # Returns
    /// A new `Duration` object representing the time interval in seconds
    pub fn from_seconds(seconds: f64) -> Self {
        Self {
            usec: crate::time::instant::round_us(seconds * 1_000_000.0),
        }
    }

    /// Create a new duration object from minutes
    ///
    /// # Arguments
    /// * `minutes` - The duration in minutes
    ///
    /// # Returns
    /// A new `Duration` object representing the time interval in minutes
    pub fn from_minutes(minutes: f64) -> Self {
        Self {
            usec: crate::time::instant::round_us(minutes * 60_000_000.0),
        }
    }

    /// Create a new duration object from microseconds
    ///
    /// # Arguments
    /// * `usec` - The duration in microseconds
    ///
    /// # Returns
    /// A new `Duration` object representing the time interval in microseconds
    pub const fn from_microseconds(usec: i64) -> Self {
        Self { usec }
    }

    /// Create a new duration object from milliseconds
    ///
    /// # Arguments
    /// * `milliseconds` - The duration in milliseconds
    ///
    /// # Returns
    /// A new `Duration` object representing the time interval in milliseconds
    pub fn from_milliseconds(milliseconds: f64) -> Self {
        Self {
            usec: crate::time::instant::round_us(milliseconds * 1_000.0),
        }
    }

    /// Create a new duration object from days
    ///
    /// # Arguments
    /// * `days` - The duration in days
    ///
    /// # Returns
    /// A new `Duration` object representing the time interval in days
    pub fn from_days(days: f64) -> Self {
        Self {
            usec: crate::time::instant::days_to_us(days),
        }
    }

    /// Create a new duration object from hours
    ///
    /// # Arguments
    /// * `hours` - The duration in hours
    ///
    /// # Returns
    /// A new `Duration` object representing the time interval in hours
    pub fn from_hours(hours: f64) -> Self {
        Self {
            usec: crate::time::instant::round_us(hours * 3_600_000_000.0),
        }
    }

    /// A zero-duration object
    /// # Returns
    /// A `Duration` object representing zero time
    pub const fn zero() -> Self {
        Self { usec: 0 }
    }

    /// Represent duration as days
    ///
    /// # Returns
    /// The duration in days
    pub fn as_days(&self) -> f64 {
        crate::time::instant::us_to_days(self.usec)
    }

    /// Represent duration as seconds
    ///
    /// # Returns
    /// The duration in seconds
    pub fn as_seconds(&self) -> f64 {
        self.usec as f64 / 1_000_000.0
    }

    /// Represent duration as hours
    ///
    /// # Returns
    /// The duration in hours
    pub fn as_hours(&self) -> f64 {
        self.usec as f64 / 3_600_000_000.0
    }

    /// Represent duration as minutes
    ///
    /// # Returns
    /// The duration in minutes
    pub fn as_minutes(&self) -> f64 {
        self.usec as f64 / 60_000_000.0
    }

    /// Represent duration as microseconds
    ///
    /// # Returns
    /// The duration in microseconds
    pub const fn as_microseconds(&self) -> i64 {
        self.usec
    }
}

impl std::fmt::Display for Duration {
    /// Under one second, a count of microseconds (`250 usec`); otherwise
    /// days, hours, minutes and seconds (`1 minutes 30.000000 seconds`).
    /// A negative duration is the same with a leading minus sign
    /// (`-1 minutes 30.000000 seconds`).
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.usec < 0 {
            f.write_str("-")?;
        }
        // `unsigned_abs`: the magnitude of `i64::MIN` does not fit an i64
        let mut rem = self.usec.unsigned_abs();
        if rem < 1_000_000 {
            return write!(f, "{} usec", rem);
        }
        for (unit, name) in [
            (86_400_000_000, "days"),
            (3_600_000_000, "hours"),
            (60_000_000, "minutes"),
        ] {
            if rem >= unit {
                write!(f, "{} {} ", rem / unit, name)?;
                rem %= unit;
            }
        }
        write!(f, "{:.6} seconds", rem as f64 / 1_000_000.0)
    }
}
