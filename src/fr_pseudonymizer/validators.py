"""Checksum validators for French identifiers.

A regex alone flags any 15-digit number as a NIR; the control key cuts those
false positives (invoice numbers, order ids) to almost zero.
"""

from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^0-9A-Za-z]")


def compact(value: str) -> str:
    """Strip spaces, dots and dashes."""
    return _NON_ALNUM.sub("", value)


def nir_key(body13: str) -> int:
    """Control key of a NIR given its first 13 characters (Corsica: 2A -> 19, 2B -> 18)."""
    digits = body13.upper().replace("2A", "19").replace("2B", "18")
    return 97 - int(digits) % 97


def is_valid_nir(value: str) -> bool:
    """French social security number: 13 characters + 2-digit key, key = 97 - (n mod 97)."""
    v = compact(value).upper()
    if not re.fullmatch(r"[1-478]\d{4}(?:\d{2}|2A|2B)\d{6}\d{2}", v):
        return False
    month = int(v[3:5])
    if not (1 <= month <= 12 or 20 <= month <= 42 or 50 <= month <= 99):
        return False
    return nir_key(v[:13]) == int(v[13:])


def iban_checksum_ok(value: str) -> bool:
    """ISO 13616 mod-97 check, any country."""
    v = compact(value).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", v):
        return False
    rearranged = v[4:] + v[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


def iban_check_digits(country: str, bban: str) -> str:
    """Compute the two IBAN check digits for a country code and BBAN."""
    numeric = "".join(str(int(ch, 36)) for ch in (bban + country.upper() + "00"))
    return f"{98 - int(numeric) % 97:02d}"


def luhn_ok(value: str) -> bool:
    """Luhn check on a payment card number (13 to 19 digits)."""
    digits = compact(value)
    return digits.isdigit() and 13 <= len(digits) <= 19 and _luhn_valid(digits)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(partial: str) -> str:
    """Digit to append to ``partial`` so the result passes the Luhn check."""
    for d in "0123456789":
        if _luhn_valid(partial + d):
            return d
    raise ValueError("unreachable")
