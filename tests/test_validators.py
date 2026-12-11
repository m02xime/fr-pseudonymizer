from fr_pseudonymizer.validators import (
    iban_check_digits,
    iban_checksum_ok,
    is_valid_nir,
    luhn_check_digit,
    luhn_ok,
    nir_key,
)


def test_nir_key_and_validation() -> None:
    body = "1850576540123"
    key = nir_key(body)
    assert is_valid_nir(f"{body}{key:02d}")
    assert not is_valid_nir(f"{body}{(key % 97) + 1:02d}")


def test_nir_accepts_spaces_and_corsica() -> None:
    body = "290092A123456"
    nir = f"{body}{nir_key(body):02d}"
    assert is_valid_nir(nir)
    spaced = f"{nir[0]} {nir[1:3]} {nir[3:5]} {nir[5:7]} {nir[7:10]} {nir[10:13]} {nir[13:]}"
    assert is_valid_nir(spaced)


def test_nir_rejects_bad_month_and_sex() -> None:
    body = "1851376540123"  # month 13
    assert not is_valid_nir(f"{body}{nir_key(body):02d}")
    body = "5850576540123"  # first digit 5
    assert not is_valid_nir(f"{body}{nir_key(body):02d}")


def test_iban() -> None:
    assert iban_checksum_ok("FR76 3000 6000 0112 3456 7890 189")
    assert not iban_checksum_ok("FR76 3000 6000 0112 3456 7890 188")
    bban = "30006000011234567890189"
    assert iban_check_digits("FR", bban) == "76"


def test_luhn() -> None:
    assert luhn_ok("4111 1111 1111 1111")
    assert not luhn_ok("4111 1111 1111 1112")
    assert not luhn_ok("1234")
    assert luhn_check_digit("411111111111111") == "1"
