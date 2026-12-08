"""Curated vocabulary for synthetic documents.

All people, airlines, hotels, and rental companies are fictional. Airports use real public
IATA codes so the data looks realistic. Curated lists (not Faker) keep generation fully
deterministic across library versions.
"""

from __future__ import annotations

FIRST_NAMES = [
    "Amara",
    "Bastian",
    "Chen",
    "Dalia",
    "Elif",
    "Farid",
    "Greta",
    "Hiro",
    "Ines",
    "Jonas",
    "Kavya",
    "Lukas",
    "Mei",
    "Nadia",
    "Omar",
    "Priya",
    "Quentin",
    "Rosa",
    "Sven",
    "Tamar",
    "Uma",
    "Viktor",
    "Wen",
    "Ximena",
    "Yusuf",
    "Zoe",
    "Mateo",
    "Leila",
    "Arjun",
    "Sofia",
]
LAST_NAMES = [
    "Abara",
    "Berg",
    "Castillo",
    "Dubois",
    "Eriksen",
    "Fontaine",
    "Gupta",
    "Haddad",
    "Ito",
    "Jensen",
    "Kowalski",
    "Lindqvist",
    "Moreau",
    "Nakamura",
    "Okafor",
    "Petrov",
    "Quinn",
    "Rossi",
    "Silva",
    "Tanaka",
    "Ueda",
    "Varga",
    "Weber",
    "Xu",
    "Yilmaz",
    "Zhang",
    "Novak",
]

# (IATA code, city)
AIRPORTS = [
    ("SEA", "Seattle"),
    ("SFO", "San Francisco"),
    ("LAX", "Los Angeles"),
    ("JFK", "New York"),
    ("ORD", "Chicago"),
    ("DEN", "Denver"),
    ("BOS", "Boston"),
    ("YVR", "Vancouver"),
    ("LHR", "London"),
    ("CDG", "Paris"),
    ("FRA", "Frankfurt"),
    ("AMS", "Amsterdam"),
    ("MAD", "Madrid"),
    ("FCO", "Rome"),
    ("NRT", "Tokyo"),
    ("ICN", "Seoul"),
    ("SIN", "Singapore"),
    ("HKG", "Hong Kong"),
    ("SYD", "Sydney"),
    ("DXB", "Dubai"),
]

# (fictional airline name, 2-character designator)
AIRLINES = [
    ("Aurora Airways", "AU"),
    ("Bluecrest Air", "BQ"),
    ("Cirrus Pacific", "C7"),
    ("Northwind Airlines", "NW"),
    ("Solstice Air", "S4"),
    ("Meridian Jet", "MJ"),
]

HOTELS = [
    "Harborlight Hotel",
    "The Juniper Suites",
    "Cobalt Inn",
    "Maple & Stone Residences",
    "Lumen Grand",
    "Seabreeze Lodge",
    "The Atlas House",
    "Quietwater Hotel",
]

CAR_PROVIDERS = ["DriveNimbus", "Roadlark Rentals", "Velo Car Hire", "Keystone Auto Rent"]

CAR_CLASSES = ["Economy", "Compact", "Midsize SUV", "Full-size", "Electric Compact"]
ROOM_TYPES = ["Standard King", "Deluxe Twin", "Junior Suite", "Superior Queen"]

# (ISO 4217, symbol or None, decimal style: "dot" = 1,234.50, "comma" = 1.234,50)
CURRENCIES = [
    ("USD", "$", "dot"),
    ("EUR", "€", "comma"),
    ("GBP", "£", "dot"),
    ("JPY", "¥", "dot"),
    ("CAD", None, "dot"),
    ("SGD", None, "dot"),
]

NEWSLETTER_TOPICS = [
    "spring sale on European routes",
    "new lounge openings",
    "loyalty tier changes",
    "updated baggage allowances",
    "a refreshed mobile app",
]
