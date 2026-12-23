import asyncio
import re


class PIIMasker:
    """
    Masks PII (emails, phone numbers, CPF, CEP, street addresses) from documents.
    """
    def __init__(self):
        self.email_regex = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        # Alternatives, in order: international "+<country> <area> <local>" numbers
        # (e.g. Brazilian mobiles: +55 84 99958-2391, which don't fit a 3-3-4
        # grouping), Brazilian numbers without +55, and the original North-American 3-3-4 style without a
        # leading '+'. Keeping them separate (rather than one loose "8+ digits
        # with separators" pattern) avoids masking date ranges like "2019-2023".
        self.phone_regex = re.compile(
            r'\+\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,5}[-.\s]?\d{0,4}'
            # Mobile, area code optional: (84) 91234-5678, 84 91234-5678, 91234-5678
            r'|(?<![\w.-])(?:\(0?\d{2}\)\s*|0?\d{2}[-.\s]+)?9\d{4}[-.\s–]\d{4}(?![\w-])'
            # Landline, area code required, never a year range: (11) 3123-4567
            r'|(?<![\w.-])(?:\(0?\d{2}\)\s*|0?\d{2}[-.\s]+)'
            r'(?!(?:19|20)\d{2}[-.\s–]+(?:19|20)\d{2})[2-9]\d{3}[-–]\d{4}(?![\w-])'
            # Digits only, as in wa.me links: 5584912345678, (84)912345678
            r'|(?<!\d)(?:55)?(?:\([1-9]\d\)\s*|[1-9]\d\s?)9\d{8}(?!\d)'
            r'|\b\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'
        )
        # Brazilian CPF, canonical punctuated form only (XXX.XXX.XXX-XX).
        # Bare 11-digit runs aren't matched - too easy to collide with
        # unrelated numeric IDs and produce false positives.
        self.cpf_regex = re.compile(r'\b\d{3}\.\d{3}\.\d{3}-\d{2}\b')
        # Brazilian postal code: 05068-001, 05.068-001
        self.cep_regex = re.compile(r'(?<![\w.-])\d{2}\.?\d{3}-\d{3}(?![\w-])')
        # Street type + name + number. A lowercase name needs a comma before the
        # number, so prose like "na rua por 3 anos" is kept.
        self.address_regex = re.compile(
            r'\b(?i:rua|avenida|av\.?|travessa|alameda)\s+'
            r'(?:(?=[A-ZÀ-Ý\d])[^\n,;]{2,60}?(?:\s*[,–-]\s*|\s+)|[^\n,;]{2,60}?\s*,\s*)'
            r'(?i:n(?:[º°o]|úmero|umero)?\.?\s*)?'
            r'(?!(?:19|20)\d{2}\s*[-–]\s*(?:19|20)\d{2})'
            r'(?:\d{1,3}\.\d{3}|\d{1,5})(?!\d)'
        )

    def mask_text(self, text: str) -> str:
        text = self.email_regex.sub("[EMAIL]", text)
        text = self.phone_regex.sub("[PHONE]", text)
        text = self.cpf_regex.sub("[CPF]", text)
        text = self.cep_regex.sub("[CEP]", text)
        text = self.address_regex.sub("[ADDRESS]", text)
        return text

    async def mask_documents_async(self, texts: list[str]) -> list[str]:
        # Simulating async processing for heavy masking tasks
        loop = asyncio.get_event_loop()
        masked_texts = await asyncio.gather(*[loop.run_in_executor(None, self.mask_text, text) for text in texts])
        return masked_texts
