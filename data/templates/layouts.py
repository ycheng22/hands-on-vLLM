"""Five document layouts. Each renders all four doc types.

A template family is `<doc_type>_<layout>`. Splits are assigned by layout
(see `data/splits.py`), so test layouts are never seen during calibration or dev.
`other` documents are deliberate negatives: they mention cities, dates, or money,
but contain no booking, so their gold label is empty.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from data.templates.common import Record, Style, fill, fmt_date, fmt_money, fmt_name, fmt_time


def _names(rec: Record, style: Style) -> list[str]:
    return [fmt_name(f, last, style.name) for f, last in rec.travelers]


def _money(rec: Record, style: Style, key: str = "amount") -> str:
    p = rec.price or rec.extras["fake_price"]
    return fmt_money(p[key], p["currency"], style.money)


def _side(rec: Record, style: Style, amount: float) -> str:
    """A secondary amount (fee, tax) in the record's currency: a distractor next to the total."""
    cur = (rec.price or rec.extras["fake_price"])["currency"]
    return fmt_money(amount, cur, style.money)


def _dt(t, style: Style) -> str:
    return f"{fmt_date(t.date(), style.date)} {fmt_time(t, style.time)}"


# --------------------------------------------------------------------------- email


def email(rec: Record, rng: random.Random, s: Style) -> str:
    ex, names = rec.extras, _names(rec, s)
    out: list[str] = []
    if rec.doc_type == "flight":
        out.append(
            fill(
                "Subject: Your {airline} booking is confirmed\n\nHi {first},\n\n"
                "Thanks for flying with {airline}!",
                rng,
                s,
                airline=rec.provider,
                first=rec.travelers[0][0],
            )
        )
        if rec.booking_reference:
            out.append(fill("Your booking reference is {ref}.", rng, s, ref=ex["ref_display"]))
        out.append(fill("Passengers: {names}\n", rng, s, names=", ".join(names)))
        for seg in rec.segments:
            out.append(
                fill(
                    "Flight {fn}: {oc} ({o}) to {dc} ({d})\nDeparts {dep}, arrives {arr}.",
                    rng,
                    s,
                    fn=seg["display_fn"],
                    oc=seg["origin"][1],
                    o=seg["origin"][0],
                    dc=seg["destination"][1],
                    d=seg["destination"][0],
                    dep=_dt(seg["depart"], s),
                    arr=_dt(seg["arrive"], s),
                )
            )
        if rec.price:
            out.append(fill("\nTotal charged: {total}", rng, s, total=_money(rec, s)))
        out.append(
            fill(
                "Checked bags ({fee} each) are paid at the airport.\n\n"
                "Safe travels,\nThe {airline} team",
                rng,
                s,
                fee=_side(rec, s, ex["fee"]),
                airline=rec.provider,
            )
        )
    elif rec.doc_type == "hotel":
        out.append(
            fill(
                "Subject: Reservation confirmed at {hotel}\n\nDear {name},\n\n"
                "We look forward to welcoming you to {hotel} in {city}.",
                rng,
                s,
                hotel=rec.provider,
                name=names[0],
                city=ex["city_display"],
            )
        )
        if rec.booking_reference:
            out.append(fill("Confirmation number: {ref}", rng, s, ref=ex["ref_display"]))
        out.append(
            fill(
                "Guests: {names}\nCheck-in: {cin} (from 15:00)\n"
                "Check-out: {cout} (by 11:00)\nRoom: {room}, {n} nights",
                rng,
                s,
                names=", ".join(names),
                cin=fmt_date(rec.stay["start"], s.date),
                cout=fmt_date(rec.stay["end"], s.date),
                room=ex["room"],
                n=str(ex["nights"]),
            )
        )
        if rec.price:
            out.append(
                fill("Total for your stay: {total} (taxes included).", rng, s, total=_money(rec, s))
            )
        out.append(
            fill(
                "A city tax of {fee} per night is paid at the hotel.\n\nWarm regards,\n"
                "Front Office",
                rng,
                s,
                fee=_side(rec, s, ex["fee"]),
            )
        )
    elif rec.doc_type == "car_rental":
        out.append(
            fill(
                "Subject: {prov} rental confirmation\n\nHello {name},\n\nYour {car} is reserved.",
                rng,
                s,
                prov=rec.provider,
                name=names[0],
                car=ex["car"],
            )
        )
        if rec.booking_reference:
            out.append(fill("Reservation no. {ref}", rng, s, ref=ex["ref_display"]))
        out.append(
            fill(
                "Driver(s): {names}\nPick-up: {city} airport desk, {pu}\n"
                "Return: same location, {ret}",
                rng,
                s,
                names=", ".join(names),
                city=ex["city_display"],
                pu=_dt(ex["pickup"], s),
                ret=_dt(ex["return"], s),
            )
        )
        if rec.price:
            out.append(fill("Estimated total: {total}", rng, s, total=_money(rec, s)))
        out.append(fill("Optional child seat: {fee}/day.", rng, s, fee=_side(rec, s, ex["fee"])))
    else:
        out.append(
            fill(
                "Subject: News from {airline}: {topic}\n\nHi there,\n\n"
                "We're excited to share {topic}. Members save up to {pct}% on fares "
                "from {price}.\nThis is a marketing message; no booking is attached.",
                rng,
                s,
                airline=ex["brand"],
                topic=ex["topic"],
                pct=str(ex["pct"]),
                price=_money(rec, s),
            )
        )
    return "\n".join(out)


# --------------------------------------------------------------------------- receipt


def receipt(rec: Record, rng: random.Random, s: Style) -> str:
    ex, names = rec.extras, _names(rec, s)
    out: list[str] = []
    title = {
        "flight": "E-TICKET RECEIPT",
        "hotel": "GUEST FOLIO",
        "car_rental": "RENTAL AGREEMENT",
        "other": "POINTS STATEMENT",
    }[rec.doc_type]
    brand = rec.provider if rec.doc_type != "other" else ex["brand"]
    out.append(fill("{brand} - {title}\n", rng, s, brand=brand.upper(), title=title))
    if rec.booking_reference:
        label = {"flight": "Booking ref", "hotel": "Folio no.", "car_rental": "Agreement #"}
        out.append(fill("{label}: {ref}", rng, s, label=label[rec.doc_type], ref=ex["ref_display"]))
    if rec.doc_type == "flight":
        for i, n in enumerate(names, 1):
            out.append(fill("Passenger {i}: {n}", rng, s, i=str(i), n=n))
        for i, seg in enumerate(rec.segments, 1):
            out.append(
                fill(
                    "SEG {i}  {fn}  {o}-{d}  DEP {dep}  ARR {arr}",
                    rng,
                    s,
                    i=str(i),
                    fn=seg["display_fn"],
                    o=seg["origin"][0],
                    d=seg["destination"][0],
                    dep=_dt(seg["depart"], s),
                    arr=_dt(seg["arrive"], s),
                )
            )
    elif rec.doc_type == "hotel":
        out.append(
            fill(
                "Guest(s): {names}\nProperty city: {city}\nArrival: {cin}\n"
                "Departure: {cout}\nRoom: {room}",
                rng,
                s,
                names="; ".join(names),
                city=ex["city_display"],
                cin=fmt_date(rec.stay["start"], s.date),
                cout=fmt_date(rec.stay["end"], s.date),
                room=ex["room"],
            )
        )
    elif rec.doc_type == "car_rental":
        out.append(
            fill(
                "Renter: {names}\nPick-up branch: {city}\nOut: {pu}\nDue back: {ret}\n"
                "Vehicle class: {car}",
                rng,
                s,
                names="; ".join(names),
                city=ex["city_display"],
                pu=_dt(ex["pickup"], s),
                ret=_dt(ex["return"], s),
                car=ex["car"],
            )
        )
    else:
        out.append(
            fill(
                "Opening balance: {a} pts\nEarned this month: {b} pts\n"
                "Closing balance: {c} pts\nRedeem from {price} per award seat.",
                rng,
                s,
                a=f"{ex['pts']:,}",
                b=f"{ex['earned']:,}",
                c=f"{ex['pts'] + ex['earned']:,}",
                price=_money(rec, s),
            )
        )
    if rec.price:
        out.append(
            fill(
                "\nSubtotal: {base}\nTaxes & fees: {tax}\nTOTAL: {total}",
                rng,
                s,
                base=_money(rec, s, "base"),
                tax=_money(rec, s, "tax"),
                total=_money(rec, s),
            )
        )
    if rec.doc_type != "other":
        out.append(fill("Payment: card ending {card}", rng, s, card=ex["card"]))
    return "\n".join(out)


# --------------------------------------------------------------------------- sms


def sms(rec: Record, rng: random.Random, s: Style) -> str:
    ex, names = rec.extras, _names(rec, s)
    ref = f" conf {ex['ref_display']}" if rec.booking_reference else ""
    total = f" Total {_money(rec, s)}." if rec.price else ""
    if rec.doc_type == "flight":
        legs = "; then ".join(
            f"{seg['display_fn']} {seg['origin'][0]}>{seg['destination'][0]} "
            f"dep {_dt(seg['depart'], s)} arr {_dt(seg['arrive'], s)}"
            for seg in rec.segments
        )
        return fill(
            "{airline}: {who}{ref}. {legs}.{total} Check in online 24h before.",
            rng,
            s,
            airline=rec.provider,
            who=" & ".join(names),
            ref=ref,
            legs=legs,
            total=total,
        )
    if rec.doc_type == "hotel":
        return fill(
            "{hotel}: booking{ref} for {who}, {city}, in {cin} out {cout}.{total} "
            "Reply STOP to opt out.",
            rng,
            s,
            hotel=rec.provider,
            ref=ref,
            who=" & ".join(names),
            city=ex["city_display"],
            cin=fmt_date(rec.stay["start"], s.date),
            cout=fmt_date(rec.stay["end"], s.date),
            total=total,
        )
    if rec.doc_type == "car_rental":
        return fill(
            "{prov}: {who}, your {car}{ref} is ready {pu} at {city}. Return by {ret}.{total}",
            rng,
            s,
            prov=rec.provider,
            who=" & ".join(names),
            car=ex["car"],
            ref=ref,
            pu=_dt(ex["pickup"], s),
            city=ex["city_display"],
            ret=_dt(ex["return"], s),
            total=total,
        )
    return fill(
        "{brand}: your verification code is {code}. Never share it. Fares from {price}.",
        rng,
        s,
        brand=ex["brand"],
        code=ex["code"],
        price=_money(rec, s),
    )


# --------------------------------------------------------------------------- itinerary


def itinerary(rec: Record, rng: random.Random, s: Style) -> str:
    s = Style(date="dmy_slash", time=s.time, money=s.money, name=s.name, noise=s.noise)
    ex, names = rec.extras, _names(rec, s)
    out = [fill("TRAVEL ITINERARY\nNote: dates are DD/MM/YYYY; times are local.\n", rng, s)]
    if rec.doc_type != "other":
        out.append(fill("Prepared for: {names}", rng, s, names=" / ".join(names)))
    if rec.booking_reference:
        out.append(fill("Record locator: {ref}", rng, s, ref=ex["ref_display"]))
    out.append("-" * 42)
    if rec.doc_type == "flight":
        for seg in rec.segments:
            dep, arr = seg["depart"], seg["arrive"]
            arr_txt = fmt_time(arr, s.time)
            if arr.date() != dep.date():
                arr_txt += f" on {fmt_date(arr.date(), s.date)}"
            out.append(
                fill(
                    "{d}\n  {t}  Depart {oc} ({o}) on {airline} {fn}\n  {at}  Arrive {dc} ({dd})",
                    rng,
                    s,
                    d=fmt_date(dep.date(), s.date),
                    t=fmt_time(dep, s.time),
                    oc=seg["origin"][1],
                    o=seg["origin"][0],
                    airline=rec.provider,
                    fn=seg["display_fn"],
                    at=arr_txt,
                    dc=seg["destination"][1],
                    dd=seg["destination"][0],
                )
            )
    elif rec.doc_type == "hotel":
        out.append(
            fill(
                "Accommodation: {hotel}, {city}\n  Check-in  {cin}\n  Check-out {cout}\n  {room}",
                rng,
                s,
                hotel=rec.provider,
                city=ex["city_display"],
                cin=fmt_date(rec.stay["start"], s.date),
                cout=fmt_date(rec.stay["end"], s.date),
                room=ex["room"],
            )
        )
    elif rec.doc_type == "car_rental":
        out.append(
            fill(
                "Ground transport: {prov}, {car}\n  Collect {pu} at {city}\n  Drop off {ret}",
                rng,
                s,
                prov=rec.provider,
                car=ex["car"],
                pu=_dt(ex["pickup"], s),
                city=ex["city_display"],
                ret=_dt(ex["return"], s),
            )
        )
    else:
        out.append(
            fill(
                "Travel advisory: expect delays at {city} airport between {a} and {b} "
                "due to runway works. No action needed for existing bookings.",
                rng,
                s,
                city=ex["city_display"],
                a=fmt_date(ex["adv_start"], s.date),
                b=fmt_date(ex["adv_end"], s.date),
            )
        )
    if rec.price:
        out.append(fill("\nTrip total: {total}", rng, s, total=_money(rec, s)))
    return "\n".join(out)


# --------------------------------------------------------------------------- voucher


def voucher(rec: Record, rng: random.Random, s: Style) -> str:
    ex, names = rec.extras, _names(rec, s)
    brand = rec.provider if rec.doc_type != "other" else ex["brand"]
    out = [fill("=== E-VOUCHER === {brand}", rng, s, brand=brand.upper())]
    if rec.booking_reference:
        out.append(fill("| REF        | {ref} |", rng, s, ref=ex["ref_display"]))
    for n in names:
        out.append(fill("| TRAVELLER  | {n} |", rng, s, n=n.upper()))
    if rec.doc_type == "flight":
        out.append(fill("| FLT | FROM | TO | DEP | ARR |", rng, s))
        for seg in rec.segments:
            out.append(
                fill(
                    "| {fn} | {o} | {d} | {dep} | {arr} |",
                    rng,
                    s,
                    fn=seg["display_fn"],
                    o=seg["origin"][0],
                    d=seg["destination"][0],
                    dep=_dt(seg["depart"], s),
                    arr=_dt(seg["arrive"], s),
                )
            )
    elif rec.doc_type == "hotel":
        out.append(
            fill(
                "| HOTEL CITY | {city} |\n| IN         | {cin} |\n| OUT        | {cout} |",
                rng,
                s,
                city=ex["city_display"].upper(),
                cin=fmt_date(rec.stay["start"], s.date),
                cout=fmt_date(rec.stay["end"], s.date),
            )
        )
    elif rec.doc_type == "car_rental":
        out.append(
            fill(
                "| PICK-UP    | {city} {pu} |\n| RETURN     | {ret} |\n| CLASS      | {car} |",
                rng,
                s,
                city=ex["city_display"].upper(),
                pu=_dt(ex["pickup"], s),
                ret=_dt(ex["return"], s),
                car=ex["car"].upper(),
            )
        )
    else:
        out.append(
            fill(
                "| GIFT VALUE | {price} |\n| VALID UNTIL| {until} |\n"
                "Redeemable towards any new booking.",
                rng,
                s,
                price=_money(rec, s),
                until=fmt_date(ex["adv_end"], s.date),
            )
        )
    if rec.price:
        out.append(fill("| AMOUNT PAID | {total} |", rng, s, total=_money(rec, s)))
    return "\n".join(out)


LAYOUTS: dict[str, Callable[[Record, random.Random, Style], str]] = {
    "email": email,
    "receipt": receipt,
    "sms": sms,
    "itinerary": itinerary,
    "voucher": voucher,
}
