
import re
import math
import ipaddress
from urllib.parse import urlparse


def extract_url_features(url):

    # Add a scheme if the user doesn't provide one
    if "://" not in url:
        url = "http://" + url

    parsed = urlparse(url)

    # Extract domain
    domain = parsed.hostname or ""

    # Total URL length
    url_length = len(url)

    # Domain length
    domain_length = len(domain)

    # Check whether domain is an IP address
    try:
        ipaddress.ip_address(domain)
        is_domain_ip = 1
    except ValueError:
        is_domain_ip = 0

    # Extract TLD
    domain_parts = domain.split(".")
    tld = domain_parts[-1] if domain_parts else ""

    tld_length = len(tld)

    # Count subdomains
    no_of_subdomain = max(0, len(domain_parts) - 2)

    # Obfuscation features
    no_of_obfuscated_char = len(re.findall(r"%[0-9a-fA-F]{2}", url))

    has_obfuscation = 1 if no_of_obfuscated_char > 0 else 0

    obfuscation_ratio = no_of_obfuscated_char / max(url_length, 1)

    # Letter features
    no_of_letters = sum(c.isalpha() for c in url)

    letter_ratio = no_of_letters / max(url_length, 1)

    # Digit features
    no_of_digits = sum(c.isdigit() for c in url)

    digit_ratio = no_of_digits / max(url_length, 1)

    # Special character features
    no_of_equals = url.count("=")

    no_of_question_marks = url.count("?")

    no_of_ampersands = url.count("&")

    special_characters = re.findall(
        r"[^a-zA-Z0-9]",
        url
    )

    no_of_other_special_chars = len(special_characters)

    special_char_ratio = (
        no_of_other_special_chars / max(url_length, 1)
    )

    # HTTPS feature
    is_https = 1 if parsed.scheme == "https" else 0

    # Return features in the exact training order
    return [
        url_length,
        domain_length,
        is_domain_ip,
        tld_length,
        no_of_subdomain,
        has_obfuscation,
        no_of_obfuscated_char,
        obfuscation_ratio,
        no_of_letters,
        letter_ratio,
        no_of_digits,
        digit_ratio,
        no_of_equals,
        no_of_question_marks,
        no_of_ampersands,
        no_of_other_special_chars,
        special_char_ratio,
        is_https
    ]


# Test the function
if __name__ == "__main__":

    test_url = "https://secure-login-example.com/verify?id=123"

    features = extract_url_features(test_url)

    print("Input URL:", test_url)

    print("\nExtracted Features:")

    for index, value in enumerate(features, start=1):
        print(f"Feature {index}: {value}")

    print("\nTotal features extracted:", len(features))
