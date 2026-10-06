import json
import random

PRODUCTS = [
    "laptop", "phone", "tablet", "monitor", "printer", "headphones",
    "keyboard", "mouse", "camera", "smartwatch", "speaker", "router",
    "hard drive", "game console", "e-reader", "projector", "microphone",
    "webcam", "charger", "docking station", "soundbar", "smart bulb",
    "security camera", "fitness tracker", "drone", "graphics card",
    "ssd", "power bank", "stylus", "tripod",
]

ITEMS = ["order", "purchase", "subscription", "invoice", "shipment", "delivery"]

COLORS = ["blue", "red", "black", "white", "green", "silver", "gold", "purple", "pink", "gray"]


def expand(templates, products=PRODUCTS, items=ITEMS, colors=COLORS):
    out = []
    for t in templates:
        if "{product}" in t:
            out.extend(t.format(product=p) for p in products)
        elif "{item}" in t:
            out.extend(t.format(item=i) for i in items)
        elif "{color}" in t:
            out.extend(t.format(color=c) for c in colors)
        else:
            out.append(t)
    return out


# --- Pattern 1: escalation yes/no ---
ESC_YES = [
    "The customer received a {product} with a cracked screen.",
    "The customer's {product} arrived damaged and unusable.",
    "The customer was charged twice for the same {item}.",
    "The customer reports an unknown charge for a {item} they did not buy.",
    "The customer's {product} stopped working within a day of delivery.",
    "The customer's account was locked after several failed login attempts.",
    "The customer's {item} is missing and they urgently need it.",
    "The customer received a {product} that does not power on.",
    "The customer's {product} is overheating and producing smoke.",
    "The customer reports an unauthorized transaction on their account.",
    "The customer's {product} arrived with missing parts.",
    "The customer has contacted support four times about the same unresolved issue.",
    "The customer's refund has not arrived after three weeks.",
    "The customer's {product} was stolen from their doorstep.",
    "The customer received someone else's order by mistake.",
    "The customer's {product} is a safety hazard and could cause injury.",
    "The customer's payment failed but the money was still deducted.",
    "The customer's account shows orders they never placed.",
    "The customer's {product} arrived with a shattered display.",
    "The customer's subscription was renewed without their consent.",
    "The customer's {product} was delivered to the wrong address and is lost.",
    "The customer's {product} arrived with water damage.",
    "The customer's {product} has a battery that swelled and warped the case.",
    "The customer's {product} was tampered with before delivery.",
]

ESC_NO = [
    "The customer asks what time the support team closes today.",
    "The customer wants to change the email address on their account.",
    "The customer asks whether a {color} version of a product is available.",
    "The customer asks how long standard shipping normally takes.",
    "The customer says their package arrived early and thanks the company.",
    "The customer asks how to pair their {product} over Bluetooth.",
    "The customer wants to update their newsletter preferences.",
    "The customer asks for a copy of their latest invoice.",
    "The customer wants to know the warranty length for their {product}.",
    "The customer asks where to find the user manual for their {product}.",
    "The customer wants to add a second user to their account.",
    "The customer asks whether the {product} comes in a larger size.",
    "The customer wants to know if the store price matches online.",
    "The customer asks how to reset their account password.",
    "The customer wants to confirm their delivery address before shipping.",
    "The customer asks about the return window for unopened items.",
    "The customer wants to know if gift wrapping is available.",
    "The customer asks which payment methods are accepted.",
    "The customer wants to schedule a delivery for next week.",
    "The customer asks if the {product} supports wireless charging.",
    "The customer asks how to check their order status online.",
    "The customer wants to know if the {product} is in stock.",
    "The customer asks for the store's holiday opening hours.",
    "The customer wants to know how to leave a product review.",
    "The customer asks whether they can pick up their order in store.",
]

# --- Pattern 2: refund / replacement / escalation ---
ACT_REFUND = [
    "The customer changed their mind about an unopened {product} and wants their money back.",
    "The customer was charged for a subscription they cancelled last month.",
    "The customer ordered the wrong {product} and wants to return the unopened item.",
    "The customer decided the {product} is not what they wanted and requests a refund.",
    "The customer was billed twice for a single {item}.",
    "The customer cancelled within the return window and wants their money back.",
    "The customer received a duplicate {product} and wants to send one back.",
    "The customer no longer needs the {product} and asks for a refund.",
    "The customer was overcharged on their latest invoice.",
    "The customer wants to return an unused {product} for a full refund.",
]

ACT_REPLACE = [
    "The customer received a damaged {product} and wants a working replacement.",
    "The customer received the wrong size of clothing and wants the correct size.",
    "The customer received a defective {product} with several broken parts.",
    "The customer received the wrong model of {product}.",
    "The customer's {product} arrived with a dead pixel on the screen.",
    "The customer is missing an essential component needed to use the {product}.",
    "The customer's {product} does not match the description on the website.",
    "The customer received a {product} in the wrong color and wants the right one.",
    "The customer's {product} failed within the warranty period.",
    "The customer received a {product} with a manufacturing defect.",
]

ACT_ESCALATE = [
    "The customer's package is five days late and tracking has stopped updating.",
    "The customer has contacted support four times about the same unresolved issue.",
    "The customer's replacement {product} arrived broken as well.",
    "The customer reports an unauthorized transaction they cannot recognize.",
    "The customer's {product} was marked delivered but never arrived.",
    "The customer's refund is missing and the case has been open for a month.",
    "The customer's {product} caused an injury and they are demanding action.",
    "The customer's account was compromised and fraudulent orders were placed.",
    "The customer's {product} is a safety risk and has already caused damage.",
    "The customer's issue has been unresolved for three weeks despite repeated requests.",
]

# --- Pattern 3: severity ---
SEV_MINOR = [
    "The customer cannot find the FAQ page.",
    "The customer received the wrong color but the {product} works normally.",
    "The customer wants to change their newsletter preferences.",
    "The customer asks how to rename their saved {product} profile.",
    "The customer wants to update their display name.",
    "The customer asks where to find the {product} serial number.",
    "The customer wants to change the language of the app.",
    "The customer asks how to enable dark mode.",
    "The customer wants to remove an old address from their account.",
    "The customer asks for a digital copy of their receipt.",
]

SEV_MODERATE = [
    "The customer was charged twice for one purchase.",
    "The customer's refund is two days late.",
    "The customer's account is locked and they cannot access important documents.",
    "The customer's {product} is slow but still usable.",
    "The customer's order is delayed by a week.",
    "The customer's {product} has a minor cosmetic scratch.",
    "The customer's subscription was cancelled by mistake.",
    "The customer's {product} battery drains faster than expected.",
    "The customer's delivery address was entered incorrectly.",
    "The customer's {product} makes an unusual noise but works.",
]

SEV_SEVERE = [
    "The customer received a damaged laptop and cannot work without it.",
    "The customer reports an unknown login from another country.",
    "The customer's medication delivery is missing and they have no remaining supply.",
    "A household appliance is overheating and producing smoke.",
    "The customer's {product} caught fire while charging.",
    "The customer's account was hacked and funds were withdrawn.",
    "The customer's {product} failed during a critical medical procedure.",
    "The customer's {product} is leaking and has damaged their home.",
    "The customer's identity was stolen through their account.",
    "The customer's {product} injured a family member.",
]

# --- Pattern 4: replacement yes/no ---
REP_YES = [
    "The customer received a damaged package but everything inside works.",
    "The customer's {product} does not power on at all.",
    "The customer received the wrong model of {product}.",
    "The customer received a {product} with a dead pixel on the screen.",
    "The customer is missing an essential component needed to use the {product}.",
    "The customer's {product} arrived cracked and unusable.",
    "The customer received a {product} that fails immediately after setup.",
    "The customer's {product} has a faulty port that does not charge.",
    "The customer received a {product} with a broken hinge.",
    "The customer's {product} arrived with a non-functional screen.",
]

REP_NO = [
    "The customer received the package in perfect condition.",
    "The customer asks how to pair their {product} over Bluetooth.",
    "The customer wants to buy an additional charging cable.",
    "The customer says everything in their order works correctly.",
    "The customer asks whether the {product} is compatible with their phone.",
    "The customer wants to know how to clean their {product}.",
    "The customer asks for help setting up their new {product}.",
    "The customer wants to register their {product} for warranty.",
    "The customer asks which app works best with their {product}.",
    "The customer wants tips to extend their {product} battery life.",
]

# --- Pattern 5: primary issue ---
ISSUE_BILLING = [
    "The customer was charged twice for one order.",
    "The customer sees two identical charges on their bank statement.",
    "The customer says their invoice contains an unexpected duplicate charge.",
    "The customer was billed for a {item} they never received.",
    "The customer's invoice total does not match the order confirmation.",
    "The customer was charged the wrong amount for their {item}.",
    "The customer's discount code was not applied to their bill.",
    "The customer was charged a fee that was never disclosed.",
    "The customer's subscription price increased without notice.",
    "The customer was billed after cancelling their subscription.",
    "The customer was charged for an item that was out of stock.",
    "The customer's receipt shows a higher price than advertised.",
    "The customer was billed monthly instead of annually.",
    "The customer's refund was issued as store credit without consent.",
    "The customer was charged for expedited shipping they did not select.",
    "The customer's {item} was charged at full price despite a sale.",
    "The customer was charged a restocking fee that was not mentioned.",
    "The customer's {item} shows a charge for an item they returned.",
    "The customer was billed for two years of a one-year subscription.",
    "The customer's payment was taken twice due to a checkout error.",
    "The customer was charged in the wrong currency.",
    "The customer's {item} total includes an unexplained surcharge.",
    "The customer was billed for a free trial that should have ended.",
    "The customer's account was charged after a failed cancellation.",
]

ISSUE_SECURITY = [
    "The customer reports an unauthorized card payment.",
    "The customer says someone else may have accessed their account.",
    "The customer reports a login from an unfamiliar device.",
    "The customer's password was changed without their knowledge.",
    "The customer received a login alert for an unknown location.",
    "The customer's account shows orders they never placed.",
    "The customer suspects their payment details were stolen.",
    "The customer's two-factor authentication was disabled unexpectedly.",
    "The customer received a phishing email claiming to be from the company.",
    "The customer's personal data may have been exposed in a breach.",
    "The customer's account was accessed from a new country.",
    "The customer received a password reset they did not request.",
    "The customer's saved card was used without authorization.",
    "The customer noticed unfamiliar devices linked to their account.",
    "The customer's email was changed without their consent.",
    "The customer's account was accessed using a leaked password.",
    "The customer received a security alert for a blocked login attempt.",
    "The customer's recovery email was changed without their knowledge.",
    "The customer found an unfamiliar payment method saved to their account.",
    "The customer's account was used to place orders from another country.",
    "The customer received a one-time code they did not request.",
    "The customer's session was hijacked and settings were changed.",
    "The customer's account was linked to an unknown phone number.",
    "The customer's security questions were reset by someone else.",
]

ISSUE_SHIPPING = [
    "The customer's package has not arrived.",
    "Tracking has shown the customer's package as in transit for a week.",
    "The customer's parcel was marked delivered but cannot be found.",
    "The customer's order was shipped to the wrong address.",
    "The customer's package arrived later than the promised date.",
    "The customer's shipment is stuck at a sorting facility.",
    "The customer's delivery was returned to sender without explanation.",
    "The customer's package arrived with visible damage to the box.",
    "The customer's order was split and only part of it arrived.",
    "The customer's tracking number does not work.",
    "The customer's package is delayed due to a carrier issue.",
    "The customer's order has not shipped after a week.",
    "The customer's delivery arrived at the wrong address.",
    "The customer's package was left in the rain and damaged.",
    "The customer's shipment is missing an item from the box.",
    "The customer's package was delivered to a neighbor by mistake.",
    "The customer's order was cancelled by the carrier without notice.",
    "The customer's package shows no tracking updates for two weeks.",
    "The customer's delivery was delayed by a warehouse backlog.",
    "The customer's package arrived with the seal broken.",
    "The customer's order was shipped after the promised delivery date.",
    "The customer's package is being held at customs unexpectedly.",
    "The customer's delivery was rescheduled without notification.",
    "The customer's package arrived at the wrong pickup location.",
]


def build():
    entries = []

    def add(states, question, options, answer):
        for s in states:
            entries.append({
                "state": s,
                "question": question,
                "options": options,
                "answer": answer,
            })

    add(expand(ESC_YES), "Should this case be escalated?", ["yes", "no"], "yes")
    add(expand(ESC_NO), "Should this case be escalated?", ["yes", "no"], "no")

    add(expand(ACT_REFUND), "What should happen?", ["refund", "replacement", "escalation"], "refund")
    add(expand(ACT_REPLACE), "What should happen?", ["refund", "replacement", "escalation"], "replacement")
    add(expand(ACT_ESCALATE), "What should happen?", ["refund", "replacement", "escalation"], "escalation")

    add(expand(SEV_MINOR), "How severe is the issue?", ["minor", "moderate", "severe"], "minor")
    add(expand(SEV_MODERATE), "How severe is the issue?", ["minor", "moderate", "severe"], "moderate")
    add(expand(SEV_SEVERE), "How severe is the issue?", ["minor", "moderate", "severe"], "severe")

    add(expand(REP_YES), "Should a replacement be offered?", ["yes", "no"], "yes")
    add(expand(REP_NO), "Should a replacement be offered?", ["yes", "no"], "no")

    add(expand(ISSUE_BILLING), "What is the primary issue?", ["billing error", "security concern", "shipping problem"], "billing error")
    add(expand(ISSUE_SECURITY), "What is the primary issue?", ["billing error", "security concern", "shipping problem"], "security concern")
    add(expand(ISSUE_SHIPPING), "What is the primary issue?", ["billing error", "security concern", "shipping problem"], "shipping problem")

    return entries


def main():
    path = "data/train.jsonl"

    existing = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                existing.append(json.loads(line))

    existing_states = {e["state"] for e in existing}

    candidates = build()

    # Deduplicate within generated set and against existing file.
    seen = set(existing_states)
    unique = []
    for e in candidates:
        if e["state"] in seen:
            continue
        seen.add(e["state"])
        unique.append(e)

    # Target ~1950 new entries.
    target = 1950
    if len(unique) > target:
        rng = random.Random(42)
        rng.shuffle(unique)
        unique = unique[:target]

    with open(path, "a", encoding="utf-8") as f:
        for e in unique:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"Existing: {len(existing)}")
    print(f"Added: {len(unique)}")
    print(f"Total: {len(existing) + len(unique)}")


if __name__ == "__main__":
    main()