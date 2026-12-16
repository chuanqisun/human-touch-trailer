"""
Exact GF(2) QArt QR Code Engine (ISO/IEC 18004 compliant).

Implements Russ Cox's QArt algorithm using exact Reed-Solomon linear algebra
over GF(2) on top of segno's verified ISO/IEC 18004 layout tables.

Every generated QR code is 100% mathematically valid with ZERO corrupted
error-correction codewords and strict Numeric-mode (<1000) compliance.
"""

from __future__ import annotations

import numpy as np
import segno
import segno.consts as consts
import segno.encoder as enc


def _rs_remainder(data_bytes: bytes | bytearray, num_ec: int) -> bytearray:
    """Compute Reed-Solomon error correction bytes for a single block."""
    gen = consts.GEN_POLY[num_ec]
    gen_log = consts.GALIOS_LOG
    gen_exp = consts.GALIOS_EXP
    len_data = len(data_bytes)
    buf = bytearray(data_bytes)
    buf.extend([0] * num_ec)
    for k in range(len_data):
        coef = buf[k]
        if coef != 0:
            lcoef = gen_log[coef]
            for n in range(num_ec):
                buf[k + n + 1] ^= gen_exp[lcoef + gen[n]]
    return buf[len_data:]


def _bits_of_int(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width - 1, -1, -1)]


def _get_version_range(version: int) -> int:
    if version < 10:
        return consts.VERSION_RANGE_01_09
    if version < 27:
        return consts.VERSION_RANGE_10_26
    return consts.VERSION_RANGE_27_40


def _build_layout(version: int, error_level: int):
    """
    Build the empty QR template matrix and exact mapping from every data/EC
    codeword bit to its (row, col) coordinate in the matrix.
    """
    size = enc.calc_matrix_size(version)
    # Build template matrix with 0x2 for unfilled codeword modules
    # make_matrix already adds timing pattern and reserves format/version regions
    matrix = enc.make_matrix(size, size)
    enc.add_finder_patterns(matrix, size, size)
    enc.add_alignment_patterns(matrix, size, size)

    # Record coordinates visited by add_codewords in exact bitstream order
    coords: list[tuple[int, int]] = []
    for right in range(size - 1, 0, -2):
        if right <= 6:
            right -= 1
        for vertical in range(size):
            for z in range(2):
                j = right - z
                upwards = (right & 2) == 0
                upwards ^= j < 6
                i = (size - 1 - vertical) if upwards else vertical
                if matrix[i][j] == 0x2:
                    coords.append((i, j))

    # Build RS block descriptors
    ec_infos = consts.ECC[version][error_level]
    blocks = []  # list of (num_data, num_ec)
    for info in ec_infos:
        num_ec = info.num_total - info.num_data
        for _ in range(info.num_blocks):
            blocks.append((info.num_data, num_ec))

    total_data_bytes = sum(d for d, _ in blocks)
    total_ec_bytes = sum(e for _, e in blocks)
    total_cw_bits = (total_data_bytes + total_ec_bytes) * 8

    assert len(coords) >= total_cw_bits, (
        f"Layout mismatch: {len(coords)} slots < {total_cw_bits} bits"
    )

    # Map each final-message byte index -> (block_idx, byte_idx_in_block)
    # Interleaved data bytes first, then interleaved EC bytes.
    max_d = max(d for d, _ in blocks)
    max_e = max(e for _, e in blocks)

    # For each block b, store list of length 8*(d+e) giving (row, col)
    block_bit_coords: list[list[tuple[int, int]]] = [
        [(-1, -1)] * (8 * (d + e)) for d, e in blocks
    ]

    msg_bit_idx = 0
    for byte_pos in range(max_d):
        for b, (d, _e) in enumerate(blocks):
            if byte_pos < d:
                for bit_in_byte in range(8):
                    block_bit_coords[b][byte_pos * 8 + bit_in_byte] = coords[msg_bit_idx]
                    msg_bit_idx += 1

    for ec_pos in range(max_e):
        for b, (d, e) in enumerate(blocks):
            if ec_pos < e:
                for bit_in_byte in range(8):
                    block_bit_coords[b][(d + ec_pos) * 8 + bit_in_byte] = coords[msg_bit_idx]
                    msg_bit_idx += 1

    remainder_coords = coords[msg_bit_idx:]

    # Build a boolean mask of fixed function pattern modules (finder, timing,
    # alignment, version, format, dark module) vs codeword modules.
    is_codeword = np.zeros((size, size), dtype=bool)
    for r, c in coords:
        is_codeword[r, c] = True

    return {
        "version": version,
        "error_level": error_level,
        "size": size,
        "blocks": blocks,
        "total_data_bytes": total_data_bytes,
        "total_ec_bytes": total_ec_bytes,
        "block_bit_coords": block_bit_coords,
        "remainder_coords": remainder_coords,
        "is_codeword": is_codeword,
        "coords": coords,
    }


def _build_payload_spec(version: int, total_data_bytes: int, url_prefix: str, alphanumeric_url: bool = False):
    """
    Construct the bit-level specification for the data stream:
      [URL segment ending with '#'] + [Numeric mode free bits] + [0000 terminator + standard pad]

    Returns:
      fixed_bits: dict[global_data_bit_idx -> 0|1]
      numeric_groups: list[list[int]]  (each is 10 global data bit indices, MSB first)
      num_digits: int
    """
    vrange = _get_version_range(version)
    bits: list[int | None] = []  # None means free bit

    if alphanumeric_url:
        # Split into uppercase alphanumeric base + byte '#'
        assert url_prefix.endswith("#"), "url_prefix must end with '#'"
        base = url_prefix[:-1].upper().encode("ascii")
        alnum_chars = consts.ALPHANUMERIC_CHARS
        # Mode: ALPHANUMERIC (0010)
        bits.extend(_bits_of_int(consts.MODE_ALPHANUMERIC, 4))
        cc_len = consts.CHAR_COUNT_INDICATOR_LENGTH[consts.MODE_ALPHANUMERIC][vrange]
        bits.extend(_bits_of_int(len(base), cc_len))
        for i in range(0, len(base), 2):
            if i + 1 < len(base):
                val = alnum_chars.index(base[i]) * 45 + alnum_chars.index(base[i + 1])
                bits.extend(_bits_of_int(val, 11))
            else:
                val = alnum_chars.index(base[i])
                bits.extend(_bits_of_int(val, 6))
        # Byte segment for '#'
        bits.extend(_bits_of_int(consts.MODE_BYTE, 4))
        cc_byte = consts.CHAR_COUNT_INDICATOR_LENGTH[consts.MODE_BYTE][vrange]
        bits.extend(_bits_of_int(1, cc_byte))
        bits.extend(_bits_of_int(ord("#"), 8))
    else:
        raw = url_prefix.encode("ascii")
        bits.extend(_bits_of_int(consts.MODE_BYTE, 4))
        cc_byte = consts.CHAR_COUNT_INDICATOR_LENGTH[consts.MODE_BYTE][vrange]
        bits.extend(_bits_of_int(len(raw), cc_byte))
        for b in raw:
            bits.extend(_bits_of_int(b, 8))

    # Numeric segment header
    cc_num = consts.CHAR_COUNT_INDICATOR_LENGTH[consts.MODE_NUMERIC][vrange]
    total_bits = total_data_bytes * 8
    header_bits = 4 + cc_num
    # Reserve 4 bits for full 0000 terminator
    avail_for_num = total_bits - len(bits) - header_bits - 4
    if avail_for_num < 10:
        raise ValueError(f"Version {version} too small for URL '{url_prefix}'")

    num_groups = avail_for_num // 10
    num_digits = num_groups * 3

    bits.extend(_bits_of_int(consts.MODE_NUMERIC, 4))
    bits.extend(_bits_of_int(num_digits, cc_num))

    numeric_groups: list[list[int]] = []
    for _ in range(num_groups):
        start = len(bits)
        numeric_groups.append(list(range(start, start + 10)))
        bits.extend([None] * 10)

    # Terminator (0000)
    bits.extend([0, 0, 0, 0])
    # Zero pad to byte boundary
    while len(bits) % 8 != 0:
        bits.append(0)
    # Standard alternating pad codewords (0xEC, 0x11)
    pad_idx = 0
    pad_bytes = (0xEC, 0x11)
    while len(bits) < total_bits:
        bits.extend(_bits_of_int(pad_bytes[pad_idx & 1], 8))
        pad_idx += 1

    assert len(bits) == total_bits
    fixed_bits = {i: b for i, b in enumerate(bits) if b is not None}
    return fixed_bits, numeric_groups, num_digits


def _render_matrix_from_data_bytes(
    version: int, error_level: int, mask_pattern: int, data_bytes: bytearray, is_codeword: np.ndarray
) -> np.ndarray:
    """Assemble final masked QR matrix using segno's own verified functions."""
    size = enc.calc_matrix_size(version)
    buff = enc.Buffer()
    for b in data_bytes:
        buff.extend(_bits_of_int(b, 8))
    final_msg = enc.make_final_message(version, error_level, buff)
    matrix = enc.make_matrix(size, size)
    enc.add_finder_patterns(matrix, size, size)
    enc.add_alignment_patterns(matrix, size, size)
    enc.add_codewords(matrix, final_msg, version)
    mask_fn = enc.get_data_mask_functions(is_micro=False)[mask_pattern]
    enc.apply_mask(matrix, mask_fn, size, size, lambda i, j: bool(is_codeword[i, j]))
    enc.add_format_info(matrix, version, error_level, mask_pattern)
    if version >= 7:
        enc.add_version_info(matrix, version)
    return np.array([[1 if c else 0 for c in row] for row in matrix], dtype=np.uint8)


class QArtSolver:
    """
    Precomputes GF(2) Reed-Solomon basis for a given (version, error_level, url_prefix)
    so solving for different targets, priorities, or masks takes only milliseconds.
    """

    def __init__(
        self,
        version: int,
        url_prefix: str = "https://humantouch.media.mit.edu#",
        error: str = "l",
        alphanumeric_url: bool = False,
    ):
        error_map = {
            "l": consts.ERROR_LEVEL_L,
            "m": consts.ERROR_LEVEL_M,
            "q": consts.ERROR_LEVEL_Q,
            "h": consts.ERROR_LEVEL_H,
        }
        self.version = version
        self.error_str = error.lower()
        self.error_level = error_map[self.error_str]
        self.url_prefix = url_prefix
        self.alphanumeric_url = alphanumeric_url

        self.layout = _build_layout(version, self.error_level)
        self.size = self.layout["size"]
        self.blocks = self.layout["blocks"]
        self.total_data_bytes = self.layout["total_data_bytes"]

        self.fixed_bits, self.numeric_groups, self.num_digits = _build_payload_spec(
            version, self.total_data_bytes, url_prefix, alphanumeric_url=alphanumeric_url
        )

        # Precompute block offsets in global data bitstream
        self.block_data_bit_offset: list[int] = []
        off = 0
        for d, _e in self.blocks:
            self.block_data_bit_offset.append(off)
            off += d * 8

        # Precompute coordinate lookup for each global data bit
        self.global_data_bit_coord: list[tuple[int, int]] = [(-1, -1)] * (self.total_data_bytes * 8)
        for b, (d, _e) in enumerate(self.blocks):
            base = self.block_data_bit_offset[b]
            for local_bit in range(d * 8):
                self.global_data_bit_coord[base + local_bit] = self.layout["block_bit_coords"][b][local_bit]

        # Precompute RS linear basis for EVERY data bit in each block:
        # block_rs_col[b][local_data_bit] = full (8*(d+e)) bit list of RS codeword
        # when only local_data_bit is 1.
        self.block_rs_basis: list[list[list[int]]] = []
        for b, (d, e) in enumerate(self.blocks):
            basis_b = []
            for local_bit in range(d * 8):
                data = bytearray(d)
                byte_i = local_bit >> 3
                bit_i = 7 - (local_bit & 7)
                data[byte_i] = 1 << bit_i
                ec = _rs_remainder(data, e)
                full = data + ec
                bit_vec = []
                for val in full:
                    for shift in range(7, -1, -1):
                        bit_vec.append((val >> shift) & 1)
                basis_b.append(bit_vec)
            self.block_rs_basis.append(basis_b)

        # Map each matrix (r, c) -> (block_idx, bit_idx_in_block)
        self.coord_to_block_bit: dict[tuple[int, int], tuple[int, int]] = {}
        for b, coords_b in enumerate(self.layout["block_bit_coords"]):
            for bit_i, rc in enumerate(coords_b):
                self.coord_to_block_bit[rc] = (b, bit_i)

        self.mask_fns = enc.get_data_mask_functions(is_micro=False)

    def _solve_once(
        self,
        target: np.ndarray,
        priority: np.ndarray,
        mask_pattern: int,
        extra_fixed: dict[int, int],
    ) -> tuple[bytearray, np.ndarray, np.ndarray]:
        """
        Solve the GF(2) system for each RS block independently given fixed bits + extra_fixed.
        Returns (data_bytes, qr_matrix, controlled_mask).
        """
        all_fixed = dict(self.fixed_bits)
        all_fixed.update(extra_fixed)
        mask_fn = self.mask_fns[mask_pattern]

        data_bytes_all = bytearray()
        controlled = np.zeros((self.size, self.size), dtype=bool)

        for b, (d, e) in enumerate(self.blocks):
            n_bits = 8 * (d + e)
            base_off = self.block_data_bit_offset[b]
            basis_b = self.block_rs_basis[b]
            coords_b = self.layout["block_bit_coords"][b]

            # Partition local data bits into fixed vs free
            free_local_bits = []
            base_cw = [0] * n_bits
            for local_bit in range(d * 8):
                gbit = base_off + local_bit
                if gbit in all_fixed:
                    if all_fixed[gbit] == 1:
                        col = basis_b[local_bit]
                        for k in range(n_bits):
                            base_cw[k] ^= col[k]
                else:
                    free_local_bits.append(local_bit)

            k_free = len(free_local_bits)

            # For each codeword bit index k in 0..n_bits-1, pack row bitmask over k_free variables
            # (Using Python big ints makes Gaussian elimination blazing fast!)
            row_masks = [0] * n_bits
            for var_idx, local_bit in enumerate(free_local_bits):
                bit_flag = 1 << var_idx
                col = basis_b[local_bit]
                for k in range(n_bits):
                    if col[k]:
                        row_masks[k] |= bit_flag

            # Order all pixels in this block by descending priority
            order = sorted(
                range(n_bits),
                key=lambda k: priority[coords_b[k][0], coords_b[k][1]],
                reverse=True,
            )

            echelon: dict[int, tuple[int, int]] = {}
            for k in order:
                if len(echelon) == k_free:
                    break
                r, c = coords_b[k]
                m_bit = 1 if mask_fn(r, c) else 0
                want = int(target[r, c])
                rhs = want ^ base_cw[k] ^ m_bit
                vec = row_masks[k]

                while vec:
                    piv = vec.bit_length() - 1
                    entry = echelon.get(piv)
                    if entry is not None:
                        vec ^= entry[0]
                        rhs ^= entry[1]
                    else:
                        echelon[piv] = (vec, rhs)
                        controlled[r, c] = True
                        break

            # Back-substitute in ascending pivot order
            sol_mask = 0
            for piv in range(k_free):
                entry = echelon.get(piv)
                if entry is not None:
                    b_vec, b_rhs = entry
                    lower = (b_vec ^ (1 << piv)) & sol_mask
                    if b_rhs ^ (lower.bit_count() & 1):
                        sol_mask |= 1 << piv

            # Reconstruct block data bytes
            block_data = bytearray(d)
            for local_bit in range(d * 8):
                gbit = base_off + local_bit
                if gbit in all_fixed:
                    val = all_fixed[gbit]
                else:
                    # Wait: map free_local_bits below directly
                    val = 0
                if val:
                    block_data[local_bit >> 3] |= 1 << (7 - (local_bit & 7))
            for var_idx, local_bit in enumerate(free_local_bits):
                if (sol_mask >> var_idx) & 1:
                    block_data[local_bit >> 3] |= 1 << (7 - (local_bit & 7))

            data_bytes_all.extend(block_data)

        qr_mat = _render_matrix_from_data_bytes(
            self.version, self.error_level, mask_pattern, data_bytes_all, self.layout["is_codeword"]
        )
        return data_bytes_all, qr_mat, controlled

    def solve(
        self,
        target: np.ndarray,
        priority: np.ndarray,
        mask_pattern: int,
    ) -> dict:
        """
        Solve QArt with iterative strict Numeric-mode (<1000) enforcement.
        Guaranteed to terminate with 100% ISO/IEC 18004 valid numeric groups.
        """
        assert target.shape == (self.size, self.size)
        assert priority.shape == (self.size, self.size)

        extra_fixed: dict[int, int] = {}
        iters = 0
        while True:
            iters += 1
            data_bytes, qr_mat, controlled = self._solve_once(
                target, priority, mask_pattern, extra_fixed
            )
            # Check all 10-bit numeric groups
            bad_groups = []
            for grp in self.numeric_groups:
                val = 0
                for gbit in grp:
                    bval = (data_bytes[gbit >> 3] >> (7 - (gbit & 7))) & 1
                    val = (val << 1) | bval
                if val >= 1000:
                    bad_groups.append(grp)

            if not bad_groups:
                break

            # For each bad group (val in 1000..1023 => top 5 bits are all 1),
            # pin the lowest-priority bit among its top 5 bits (grp[0..4]) to 0.
            # This ensures val <= 991 < 1000 permanently!
            for grp in bad_groups:
                top5 = [gbit for gbit in grp[:5] if gbit not in extra_fixed]
                if not top5:
                    raise RuntimeError("Unexpected pinned top5 group >= 1000")
                best_pin = min(
                    top5,
                    key=lambda gb: priority[
                        self.global_data_bit_coord[gb][0],
                        self.global_data_bit_coord[gb][1],
                    ],
                )
                extra_fixed[best_pin] = 0

            if iters > 30:
                raise RuntimeError("Numeric group convergence exceeded 30 iterations")

        # Compute exact match stats on codeword modules
        cw_mask = self.layout["is_codeword"]
        matches = (qr_mat == target) & cw_mask
        total_cw = int(cw_mask.sum())
        matched_cw = int(matches.sum())

        return {
            "matrix": qr_mat,
            "data_bytes": data_bytes,
            "controlled": controlled,
            "mask_pattern": mask_pattern,
            "version": self.version,
            "error": self.error_str,
            "iterations": iters,
            "pinned_numeric_bits": len(extra_fixed),
            "cw_match_ratio": matched_cw / total_cw,
            "controlled_ratio": int(controlled.sum()) / total_cw,
        }


if __name__ == "__main__":
    import zxingcpp, cv2

    print("Running QArtSolver self-test across Versions 6..12...")
    rng = np.random.default_rng(42)
    det = cv2.QRCodeDetector()
    for ver in [6, 7, 8, 9, 10, 11, 12]:
        solver = QArtSolver(ver, "https://humantouch.media.mit.edu#", error="l")
        n = solver.size
        # Synthetic concentric rings target
        yy, xx = np.mgrid[0:n, 0:n]
        dist = np.hypot((xx - n / 2) * 1.2, (yy - n / 2) * 0.95)
        target = ((dist // 2.0).astype(int) % 2 == 0).astype(np.uint8)
        priority = rng.random((n, n))
        res = solver.solve(target, priority, mask_pattern=0)
        mat = res["matrix"]

        # Render white on #1A6DFF blue with 4-module quiet zone
        pad = 4
        scale = 10
        padded = np.pad(mat, pad, constant_values=0)
        img = np.zeros((padded.shape[0] * scale, padded.shape[1] * scale, 3), dtype=np.uint8)
        img[:] = (26, 109, 255)
        img[np.repeat(np.repeat(padded, scale, axis=0), scale, axis=1) == 1] = (255, 255, 255)

        z = zxingcpp.read_barcodes(img)
        z_ok = bool(z) and z[0].text.startswith("https://humantouch.media.mit.edu#")
        c_txt, _, _ = det.detectAndDecode(255 - img[:, :, ::-1])
        c_ok = c_txt.startswith("https://humantouch.media.mit.edu#")
        print(
            f"V{ver:2d} ({n}x{n}) | controlled={res['controlled_ratio']*100:5.1f}% | "
            f"match={res['cw_match_ratio']*100:5.1f}% | iters={res['iterations']} "
            f"pins={res['pinned_numeric_bits']:2d} | zxing={z_ok} cv2={c_ok} | len={len(z[0].text) if z else 0}"
        )
