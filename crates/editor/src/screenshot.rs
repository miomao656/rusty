//! The screenshot writer.
//!
//! The offscreen evidence path reads the composited editor frame back from the
//! GPU as RGBA8 and writes it as a 24-bit Windows BMP. The `image` crate in this
//! workspace is built without the BMP feature, so the encoder lives here: a
//! `BITMAPINFOHEADER` plus bottom-up BGR rows padded to a 4-byte boundary.

use std::io::Write;

/// Write `rgba` (width × height, 4 bytes per pixel) as a 24-bit BMP to `path`.
///
/// # Errors
///
/// Returns a message naming the problem when the file cannot be written.
pub fn write_bmp(path: &str, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let width = width as usize;
    let height = height as usize;
    if rgba.len() < width * height * 4 {
        return Err(format!(
            "screenshot buffer is {} bytes, expected at least {}",
            rgba.len(),
            width * height * 4
        ));
    }

    // Each row is width * 3 bytes of BGR, padded up to a multiple of 4.
    let row_bytes = width * 3;
    let padded_row_bytes = row_bytes.div_ceil(4) * 4;
    let pixel_data_len = padded_row_bytes * height;
    let header_len = 14 + 40; // BITMAPFILEHEADER + BITMAPINFOHEADER
    let mut out = Vec::with_capacity(header_len + pixel_data_len);

    // BITMAPFILEHEADER (14 bytes).
    out.extend_from_slice(b"BM");
    let file_size = (header_len + pixel_data_len) as u32;
    out.extend_from_slice(&file_size.to_le_bytes()); // bfSize
    out.extend_from_slice(&0u16.to_le_bytes()); // bfReserved1
    out.extend_from_slice(&0u16.to_le_bytes()); // bfReserved2
    out.extend_from_slice(&(header_len as u32).to_le_bytes()); // bfOffBits

    // BITMAPINFOHEADER (40 bytes).
    out.extend_from_slice(&40u32.to_le_bytes()); // biSize
    out.extend_from_slice(&(width as u32).to_le_bytes()); // biWidth
    out.extend_from_slice(&(height as u32).to_le_bytes()); // biHeight (positive = bottom-up)
    out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    out.extend_from_slice(&24u16.to_le_bytes()); // biBitCount
    out.extend_from_slice(&0u32.to_le_bytes()); // biCompression = BI_RGB
    out.extend_from_slice(&(padded_row_bytes as u32).to_le_bytes()); // biSizeImage
    out.extend_from_slice(&0u32.to_le_bytes()); // biXPelsPerMeter
    out.extend_from_slice(&0u32.to_le_bytes()); // biYPelsPerMeter
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant

    // Pixel data, bottom row first, BGR, each row padded to 4 bytes.
    let mut row = vec![0u8; padded_row_bytes];
    for y in (0..height).rev() {
        for x in 0..width {
            let src = (y * width + x) * 4;
            let dst = x * 3;
            row[dst] = rgba[src + 2]; // B
            row[dst + 1] = rgba[src + 1]; // G
            row[dst + 2] = rgba[src]; // R
        }
        out.extend_from_slice(&row);
    }

    // Create the parent directory so the screenshot path can name a new folder.
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut file = std::fs::File::create(path)
        .map_err(|e| format!("could not create screenshot {path}: {e}"))?;
    file.write_all(&out)
        .map_err(|e| format!("could not write screenshot {path}: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_a_valid_24bit_bmp() {
        let width = 3u32;
        let height = 2u32;
        // A 3x2 image: red, green, blue on the top row; white everywhere below.
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        rgba[0..4].copy_from_slice(&[255, 0, 0, 255]);
        rgba[4..8].copy_from_slice(&[0, 255, 0, 255]);
        rgba[8..12].copy_from_slice(&[0, 0, 255, 255]);
        for px in rgba[12..].as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[255, 255, 255, 255]);
        }

        let path = std::env::temp_dir().join("editor_bmp_test.bmp");
        write_bmp(path.to_str().unwrap(), width, height, &rgba).expect("bmp written");

        let bytes = std::fs::read(&path).expect("bmp read back");
        let _ = std::fs::remove_file(&path);

        // Signature and sizes.
        assert_eq!(&bytes[0..2], b"BM");
        let file_size = u32::from_le_bytes(bytes[2..6].try_into().unwrap()) as usize;
        assert_eq!(file_size, bytes.len());
        let off_bits = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        assert_eq!(off_bits, 54);
        let bi_width = u32::from_le_bytes(bytes[18..22].try_into().unwrap());
        let bi_height = u32::from_le_bytes(bytes[22..26].try_into().unwrap());
        let bi_bits = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
        assert_eq!((bi_width, bi_height, bi_bits), (3, 2, 24));

        // Bottom-up pixel data: the first row in the file is the bottom image
        // row (white), the last row is the top image row (red, green, blue).
        let row_bytes = ((3 * 3) as usize).div_ceil(4) * 4; // 12 bytes, already aligned.
        let bottom_row = &bytes[off_bits..off_bits + row_bytes];
        let top_row = &bytes[off_bits + row_bytes..off_bits + 2 * row_bytes];
        assert_eq!(bottom_row[0..3], [255, 255, 255]); // white bottom row
        assert_eq!(top_row[0..3], [0, 0, 255]); // red -> BGR
        assert_eq!(top_row[3..6], [0, 255, 0]); // green
        assert_eq!(top_row[6..9], [255, 0, 0]); // blue
    }
}
