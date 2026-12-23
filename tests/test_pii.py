import pytest

from src.core.pii import PIIMasker

mask = PIIMasker().mask_text


@pytest.mark.parametrize("phone", [
    "(84) 91234-5678",
    "84 91234-5678",
    "(84)91234-5678",
    "84-91234-5678",
    "(084) 91234 5678",
    "91234-5678",
    "84912345678",
    "(84) 912345678",
    "(11) 3123-4567",
    "11 3123-4567",
    "+55 84 91234-5678",
    "+55 (84) 91234-5678",
    "123-456-7890",
])
def test_masks_phones(phone):
    assert mask(f"Tel: {phone}, WhatsApp") == "Tel: [PHONE], WhatsApp"


def test_masks_phone_inside_whatsapp_link():
    assert mask("https://wa.me/5584912345678") == "https://wa.me/[PHONE]"


@pytest.mark.parametrize("cep", ["05068-001", "05.068-001"])
def test_masks_cep(cep):
    assert mask(f"CEP {cep}, SP") == "CEP [CEP], SP"


@pytest.mark.parametrize("address", [
    "Rua Exemplo da Silva, 353",
    "Rua Exemplo da Silva 353",
    "rua exemplo da silva, 353",
    "RUA EXEMPLO, nº 1.234",
    "Avenida Brasil, n. 10",
    "Av. 9 de Julho, 100",
    "Av Paulista - 1000",
    "Travessa São João, número 7",
    "Alameda Santos, 45",
])
def test_masks_street_addresses(address):
    assert mask(f"Moro na {address}, Lapa") == "Moro na [ADDRESS], Lapa"


@pytest.mark.parametrize("text", [
    "GDH Studio, 2019-2023",
    "Since 03 2019-2023 and (10) 2019-2023",
    "2019 - 2023, 2019–2023",
    "2026-12-22 10:30, RSS 554 to 169MB, port 8000",
    "Python 3.11.9, 45 courses, 310h, R$ 8.000-11.000",
    "Trabalhei na rua por 3 anos",
    "Avenida Paulista, 2019-2023",
])
def test_keeps_date_ranges_and_plain_numbers(text):
    assert mask(text) == text
