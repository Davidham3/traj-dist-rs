//! Minimal geohash encoder/decoder used by the SOWD rasterizer.
//!
//! Only the operations SOWD needs are implemented: encoding a coordinate at a
//! precision in `1..=12` and decoding a hash into its cell center and
//! half-widths. The bit layout and arithmetic match `geohash` 0.13.2 (and
//! therefore upstream `geohash2` for the in-range coordinates SOWD uses).

use std::fmt;

const BASE32_CODES: [char; 32] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'j', 'k',
    'm', 'n', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
];

const DECODER: [u8; 256] = [
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0xff, 0x11, 0x12, 0xff, 0x13, 0x14, 0xff,
    0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
];

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum GeohashError {
    CoordinateRange { lon: f64, lat: f64 },
    Length(usize),
    HashLength(usize),
    HashCharacter(char),
}

impl fmt::Display for GeohashError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GeohashError::CoordinateRange { lon, lat } => {
                write!(f, "invalid coordinate range: [{lon}, {lat}]")
            }
            GeohashError::Length(len) => write!(
                f,
                "Invalid length specified: {len}. Accepted values are between 1 and 12, inclusive"
            ),
            GeohashError::HashLength(len) => write!(
                f,
                "Invalid input hash length: {len}. Accepted lengths are between 1 and 12, inclusive"
            ),
            GeohashError::HashCharacter(c) => write!(f, "invalid hash character: {c}"),
        }
    }
}

impl std::error::Error for GeohashError {}

fn spread(x: u32) -> u64 {
    let mut new_x = x as u64;
    new_x = (new_x | (new_x << 16)) & 0x0000ffff0000ffff;
    new_x = (new_x | (new_x << 8)) & 0x00ff00ff00ff00ff;
    new_x = (new_x | (new_x << 4)) & 0x0f0f0f0f0f0f0f0f;
    new_x = (new_x | (new_x << 2)) & 0x3333333333333333;
    new_x = (new_x | (new_x << 1)) & 0x5555555555555555;
    new_x
}

fn interleave(x: u32, y: u32) -> u64 {
    spread(x) | (spread(y) << 1)
}

fn squash(x: u64) -> u32 {
    let mut new_x = x & 0x5555555555555555;
    new_x = (new_x | (new_x >> 1)) & 0x3333333333333333;
    new_x = (new_x | (new_x >> 2)) & 0x0f0f0f0f0f0f0f0f;
    new_x = (new_x | (new_x >> 4)) & 0x00ff00ff00ff00ff;
    new_x = (new_x | (new_x >> 8)) & 0x0000ffff0000ffff;
    new_x = (new_x | (new_x >> 16)) & 0x00000000ffffffff;
    new_x as u32
}

fn deinterleave(x: u64) -> (u32, u32) {
    (squash(x), squash(x >> 1))
}

fn decode_range(x: u32, r: f64) -> f64 {
    let p = f64::from_bits(((x as u64) << 20) | (1023 << 52));
    2.0 * r * (p - 1.0) - r
}

fn ldexp_pow2(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

fn error_with_precision(bits: u32) -> (f64, f64) {
    let lat_bits = bits / 2;
    let long_bits = bits - lat_bits;
    (
        180.0 * ldexp_pow2(-(lat_bits as i32)),
        360.0 * ldexp_pow2(-(long_bits as i32)),
    )
}

pub(crate) fn encode_into(
    lon: f64,
    lat: f64,
    precision: usize,
    out: &mut [u8; 12],
) -> Result<usize, GeohashError> {
    if !(-180.0..=180.0).contains(&lon) || !(-90.0..=90.0).contains(&lat) {
        return Err(GeohashError::CoordinateRange { lon, lat });
    }
    if !(1..=12).contains(&precision) {
        return Err(GeohashError::Length(precision));
    }

    // Geohash uses the mantissa bits of a normalized value in [1, 2).
    // At the inclusive positive bounds (or if rounding reaches 2.0),
    // its mantissa would wrap to zero. Use the last representable cell.
    let last = 2.0_f64.to_bits() - 1;
    let lat32 = ((lat * 0.005555555555555556 + 1.5).to_bits().min(last) >> 20) as u32;
    let lon32 = ((lon * 0.002777777777777778 + 1.5).to_bits().min(last) >> 20) as u32;
    let mut interleaved_int = interleave(lat32, lon32);

    for slot in out.iter_mut().take(precision) {
        let code = (interleaved_int >> 59) as usize & 0x1f;
        *slot = BASE32_CODES[code] as u8;
        interleaved_int <<= 5;
    }
    Ok(precision)
}

#[cfg(test)]
pub(crate) fn encode(lon: f64, lat: f64, precision: usize) -> Result<String, GeohashError> {
    let mut out = [0u8; 12];
    let len = encode_into(lon, lat, precision, &mut out)?;
    Ok(std::str::from_utf8(&out[..len])
        .expect("base32 alphabet is ASCII")
        .to_owned())
}

type Bounds = ((f64, f64), (f64, f64));

fn decode_bbox(hash: &str) -> Result<Bounds, GeohashError> {
    let len = hash.len();
    if !(1..=12).contains(&len) {
        return Err(GeohashError::HashLength(len));
    }
    let bits = (len * 5) as u32;
    let mut int_hash = 0u64;
    for c in hash.bytes() {
        let value = DECODER[c as usize];
        if value == 0xff {
            return Err(GeohashError::HashCharacter(c as char));
        }
        int_hash <<= 5;
        int_hash |= value as u64;
    }

    let full_hash = int_hash << (64 - bits);
    let (lat_int, long_int) = deinterleave(full_hash);
    let lat = decode_range(lat_int, 90.0);
    let long = decode_range(long_int, 180.0);
    let (lat_err, long_err) = error_with_precision(bits);
    Ok(((long, lat), (long + long_err, lat + lat_err)))
}

pub(crate) fn decode(hash: &str) -> Result<((f64, f64), f64, f64), GeohashError> {
    let (c0, c1) = decode_bbox(hash)?;
    Ok((
        ((c0.0 + c1.0) / 2.0, (c0.1 + c1.1) / 2.0),
        (c1.0 - c0.0) / 2.0,
        (c1.1 - c0.1) / 2.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_bits(actual: f64, expected: f64) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{actual:?} != {expected:?}"
        );
    }

    #[test]
    fn encodes_reference_examples() {
        assert_eq!(encode(-120.6623, 35.3003, 5).unwrap(), "9q60y");
        assert_eq!(encode(-120.6623, 35.3003, 10).unwrap(), "9q60y60rhs");
    }

    #[test]
    fn decodes_reference_examples() {
        let ((lon, lat), dlon, dlat) = decode("9q60y").unwrap();
        assert_bits(lon, -120.65185546875);
        assert_bits(lat, 35.31005859375);
        assert_bits(dlon, 0.02197265625);
        assert_bits(dlat, 0.02197265625);

        let ((lon, lat), dlon, dlat) = decode("9q60y60rhs").unwrap();
        assert_bits(lon, -120.66229999065399);
        assert_bits(lat, 35.300298035144806);
        assert_bits(dlon, 0.000005364418029785156);
        assert_bits(dlat, 0.000002682209014892578);
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(matches!(
            encode(180.0001, 0.0, 5),
            Err(GeohashError::CoordinateRange { .. })
        ));
        assert!(matches!(
            encode(0.0, -90.0001, 5),
            Err(GeohashError::CoordinateRange { .. })
        ));
        assert!(matches!(
            encode(f64::NAN, 0.0, 5),
            Err(GeohashError::CoordinateRange { .. })
        ));
        assert!(matches!(encode(0.0, 0.0, 0), Err(GeohashError::Length(0))));
        assert!(matches!(
            encode(0.0, 0.0, 13),
            Err(GeohashError::Length(13))
        ));
        assert!(matches!(decode("a"), Err(GeohashError::HashCharacter('a'))));
        assert!(matches!(
            decode("0000000000000"),
            Err(GeohashError::HashLength(13))
        ));
        assert!(matches!(decode(""), Err(GeohashError::HashLength(0))));
    }

    #[test]
    fn accepts_domain_boundaries_at_every_precision() {
        for precision in 1..=12 {
            for (lon, lat) in [(-180.0, -90.0), (180.0, 90.0), (0.0, 0.0)] {
                let hash = encode(lon, lat, precision).unwrap();
                assert_eq!(hash.len(), precision);
                assert!(decode(&hash).is_ok());
            }
        }
    }

    #[test]
    fn positive_domain_limits_encode_the_last_cell_on_each_axis() {
        for precision in 1..=12 {
            assert_eq!(
                encode(180.0, 90.0, precision).unwrap(),
                "z".repeat(precision)
            );
            let (lat_width, lon_width) = error_with_precision((precision * 5) as u32);
            for (lon, lat, interior_lon, interior_lat) in [
                (180.0, 1.0, 180.0 - lon_width / 2.0, 1.0),
                (1.0, 90.0, 1.0, 90.0 - lat_width / 2.0),
            ] {
                assert_eq!(
                    encode(lon, lat, precision),
                    encode(interior_lon, interior_lat, precision)
                );
            }
        }
    }

    #[test]
    fn pinned_vectors_match_geohash_reference() {
        type ReferenceVector = (f64, f64, usize, &'static str, u64, u64, u64, u64);
        let vectors: &[ReferenceVector] = &[
            (
                -120.6623,
                35.3003,
                1,
                "9",
                0xc05c200000000000,
                0x4036800000000000,
                0x4036800000000000,
                0x4036800000000000,
            ),
            (
                -120.6623,
                35.3003,
                5,
                "9q60y",
                0xc05e29b800000000,
                0x4041a7b000000000,
                0x3f96800000000000,
                0x3f96800000000000,
            ),
            (
                -120.6623,
                35.3003,
                7,
                "9q60y60",
                0xc05e2a60c0000000,
                0x4041a65e80000000,
                0x3f46800000000000,
                0x3f46800000000000,
            ),
            (
                -120.6623,
                35.3003,
                12,
                "9q60y60rhsgg",
                0xc05e2a6320340000,
                0x4041a6703aac0000,
                0x3e86800000000000,
                0x3e76800000000000,
            ),
            (
                -180.0,
                -90.0,
                1,
                "0",
                0xc063b00000000000,
                0xc050e00000000000,
                0x4036800000000000,
                0x4036800000000000,
            ),
            (
                -180.0,
                -90.0,
                5,
                "00000",
                0xc0667f4c00000000,
                0xc0567e9800000000,
                0x3f96800000000000,
                0x3f96800000000000,
            ),
            (
                -180.0,
                -90.0,
                7,
                "0000000",
                0xc0667ffa60000000,
                0xc0567ff4c0000000,
                0x3f46800000000000,
                0x3f46800000000000,
            ),
            (
                -180.0,
                -90.0,
                12,
                "000000000000",
                0xc0667fffffa60000,
                0xc0567fffffa60000,
                0x3e86800000000000,
                0x3e76800000000000,
            ),
            (
                0.0,
                0.0,
                1,
                "s",
                0x4036800000000000,
                0x4036800000000000,
                0x4036800000000000,
                0x4036800000000000,
            ),
            (
                0.0,
                0.0,
                5,
                "s0000",
                0x3f96800000000000,
                0x3f96800000000000,
                0x3f96800000000000,
                0x3f96800000000000,
            ),
            (
                0.0,
                0.0,
                7,
                "s000000",
                0x3f46800000000000,
                0x3f46800000000000,
                0x3f46800000000000,
                0x3f46800000000000,
            ),
            (
                0.0,
                0.0,
                12,
                "s00000000000",
                0x3e86800000000000,
                0x3e76800000000000,
                0x3e86800000000000,
                0x3e76800000000000,
            ),
        ];
        for &(lon, lat, precision, hash, c_lon, c_lat, dlon, dlat) in vectors {
            assert_eq!(encode(lon, lat, precision).unwrap(), hash);
            let ((got_lon, got_lat), got_dlon, got_dlat) = decode(hash).unwrap();
            assert_eq!(got_lon.to_bits(), c_lon);
            assert_eq!(got_lat.to_bits(), c_lat);
            assert_eq!(got_dlon.to_bits(), dlon);
            assert_eq!(got_dlat.to_bits(), dlat);
        }
    }
}
