"""Generate the bundled sample dataset (data/sample_messages.csv).

The examples are hand-written templates with slot variations (names, amounts,
brands, links) so the demo dataset is reproducible and balanced across the
three classes: spam, phishing, legit. It is a small teaching dataset, not a
production corpus — see the README for honest limitations.

Run:  python scripts/generate_dataset.py
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

random.seed(42)

OUT = Path(__file__).resolve().parent.parent / "data" / "sample_messages.csv"

NAMES = ["Alex", "Priya", "Rahul", "Sneha", "Kiran", "Meera", "Arjun", "Divya", "Rohan", "Ananya"]
AMOUNTS = ["$500", "$1,000", "$5,000", "Rs 50,000", "Rs 1,00,000", "$10,000", "Rs 25,000"]
BRANDS = ["PayPal", "Microsoft", "Apple", "Amazon", "Netflix", "Google", "HDFC Bank", "SBI", "ICICI Bank"]
FAKE_DOMAINS = [
    "secure-verify-login.com", "account-update-center.net", "paypa1-secure.com",
    "bank-alert-verify.xyz", "login-confirm-now.top", "support-verify-account.com",
]
REAL_DOMAINS = ["paypal.com", "microsoft.com", "amazon.in", "google.com", "hdfcbank.com", "netflix.com"]
PRODUCTS = ["wireless earbuds", "smartwatch", "laptop stand", "mechanical keyboard", "running shoes", "backpack"]
COURSES = ["Machine Learning", "Data Structures", "Cloud Computing", "Cyber Security", "Operating Systems", "DBMS"]
TOPICS = ["project review", "assignment deadline", "lab session", "seminar schedule", "exam timetable", "placement drive"]


def spam_templates() -> list[str]:
    return [
        "Congratulations {name}! You have won {amount} in our international lottery draw. Claim your prize now before it expires!",
        "WINNER! Your mobile number was selected for a cash prize of {amount}. Send your details to claim today.",
        "Earn {amount} per month working from home! No experience needed. Limited seats, join now and start earning.",
        "Hot crypto tip: invest today and double your money in 7 days. Guaranteed returns, zero risk. Click to join our trading group.",
        "Lose 10 kg in 2 weeks with this miracle supplement! Doctors are shocked. Order now with 70% discount.",
        "You are pre-approved for a personal loan of {amount} at 0% interest. Apply in 2 minutes, no documents needed.",
        "Free {product} giveaway! Only 50 pieces left. Pay only shipping charges and get yours delivered tomorrow.",
        "Casino bonus alert: get {amount} free chips on signup. Play now and win big jackpots every hour.",
        "Make money online with our secret formula. Thousands are earning {amount} weekly from their phones.",
        "Exclusive offer just for you {name}: 90% off on premium watches. Sale ends tonight, hurry up!",
        "Your lucky draw ticket has won a brand new car. To receive your prize, pay the processing fee of {amount}.",
        "Work from home data entry job: earn {amount} monthly with just 1 hour daily. No interview, direct joining.",
        "Buy followers and likes instantly! 10000 followers for only {amount}. Boost your profile today.",
        "Herbal remedy that cures everything! Limited stock available. Order now and get one free.",
        "Investment opportunity: our forex signals give 300% profit monthly. Join the premium group now.",
        "You have an unclaimed gift card worth {amount}. Redeem it now before it expires today.",
        "Cheap medicines online without prescription. 80% discount on all orders. Discreet delivery guaranteed.",
        "Win a free smartphone! Just answer 3 simple questions and pay a small delivery charge of {amount}.",
        "Part-time job alert: copy paste work, earn {amount} per week. Students and housewives can apply.",
        "Your subscription won you a free vacation package. Confirm your booking by paying taxes of {amount}.",
        "Double your Bitcoin in 24 hours with our trusted doubling service. Send 0.1 BTC and receive 0.2 BTC back.",
        "Amazing weight loss tea used by celebrities. Order in the next 10 minutes for a special discount.",
        "Loan approved instantly without credit check. Get {amount} credited today. Call now to activate.",
        "Free recharge offer: get {amount} talktime on every recharge. Offer valid for today only, hurry.",
        "Online earning app: watch videos and earn {amount} daily. Download now and withdraw instantly.",
        "You are our 1,00,000th visitor! Claim your free {product} by completing this short survey.",
        "Premium dating membership free for 30 days. Meet singles near you tonight. Sign up now.",
        "Stock market secret: this penny stock will rise 500% tomorrow. Buy now before everyone else.",
        "Get rich quick with dropshipping. Our course worth {amount} is free today only for the first 100 students.",
        "Your email was chosen for a {amount} shopping voucher. Click the link and fill the form to redeem.",
    ]


def phishing_templates() -> list[str]:
    return [
        "Dear Customer, your {brand} account has been temporarily suspended due to unusual activity. Verify your identity immediately at http://{fake}/verify or your account will be closed within 24 hours.",
        "Security Alert: We detected a sign-in attempt on your {brand} account from a new device. If this was not you, secure your account now: http://{fake}/secure",
        "Your {brand} password will expire today. Click here to keep your current password: http://{fake}/password-update",
        "Dear {name}, we could not process your recent payment. Update your billing information to avoid service interruption: http://{fake}/billing",
        "Important: Your bank account will be frozen unless you complete KYC verification. Submit your details here: http://{fake}/kyc",
        "You have a pending refund of {amount} from {brand}. Confirm your bank details to receive the amount: http://{fake}/refund",
        "Your parcel could not be delivered due to an incomplete address. Pay a small redelivery fee and update your address: http://{fake}/delivery",
        "Action required: Unusual login activity detected. Verify your account within 12 hours to prevent permanent lockout: http://{fake}/login",
        "Dear user, your mailbox storage is full. Upgrade your storage now or incoming emails will be blocked: http://{fake}/mailbox",
        "Your {brand} subscription payment failed. Re-enter your card details within 48 hours to continue your subscription: http://{fake}/payment",
        "We noticed suspicious transactions on your account. Confirm your identity and review the transactions here: http://{fake}/review",
        "Your one-time password is about to expire. Share the OTP with our executive to complete verification of your account.",
        "Congratulations {name}, your account has been selected for a security upgrade. Enter your password to activate two-factor protection: http://{fake}/upgrade",
        "Tax refund notice: You are eligible for a refund of {amount}. Provide your bank account number and IFSC to process the refund: http://{fake}/tax",
        "Your debit card has been blocked for security reasons. Reactivate it by confirming your PIN at http://{fake}/card",
        "Dear Customer, update your PAN and Aadhaar details immediately to avoid your bank account being deactivated: http://{fake}/update",
        "A new device was added to your {brand} account. If you did not authorise this, cancel it here: http://{fake}/devices",
        "Your invoice is attached. Please review and make the payment to the updated bank account mentioned in the document within 2 days.",
        "HR Notice: Your salary account details need re-verification for this month's payroll. Submit your credentials at http://{fake}/payroll",
        "Your cloud storage files will be deleted in 24 hours due to a policy violation. Appeal now: http://{fake}/appeal",
        "We are updating our security system. Please re-enter your username and password to continue using your account: http://{fake}/signin",
        "Your credit card reward points worth {amount} expire today. Redeem them by logging in here: http://{fake}/rewards",
        "Dear {name}, a document was shared with you. Sign in to view the secure document: http://{fake}/document",
        "Your account shows a login from an unknown location. Verify it was you or your account will be restricted: http://{fake}/verify-login",
        "Payment confirmation required: approve the transaction of {amount} by entering your card CVV at http://{fake}/approve",
        "Your university portal password expires soon. Reset it using this link to avoid losing access during exams: http://{fake}/portal",
        "Customs fee pending for your international parcel. Pay {amount} now to release your shipment: http://{fake}/customs",
        "Your {brand} account recovery code was requested. If you did not request it, cancel the request here: http://{fake}/recovery",
        "Final notice: complete your account verification today. Failure to comply will result in permanent account closure: http://{fake}/final",
        "Dear customer, your net banking access is locked. Unlock it by verifying your credentials at http://{fake}/unlock",
    ]


def legit_templates() -> list[str]:
    return [
        "Hi {name}, the {topic} has been rescheduled to Friday at 3 PM in Room 204. Please update your calendar.",
        "Reminder: your {course} assignment is due this Sunday at 11:59 PM. Submit it through the course portal.",
        "Your order for {product} has been shipped and will arrive by Thursday. Track your package in the app.",
        "Hello {name}, your monthly account statement is ready. You can view it by logging in to the official {brand} website at {real}.",
        "The {course} lab session tomorrow will cover experiment 5. Please bring your lab record and ID card.",
        "Your interview with our team is scheduled for Monday at 11 AM. The meeting link will be shared 15 minutes before.",
        "Thank you for your payment of {amount}. Your invoice and receipt are attached for your records.",
        "Hi team, please find the minutes of today's meeting attached. Action items are listed on page 2.",
        "Your {brand} subscription renews on the 15th of next month. Manage your plan anytime from your account settings at {real}.",
        "The library book you reserved is now available for pickup at the front desk. Please collect it within 3 days.",
        "Dear {name}, your application has been received. Our team will review it and get back to you within two weeks.",
        "Reminder: the campus placement drive registration closes tomorrow. Interested students should register on the placement portal.",
        "Your flight booking is confirmed. Check-in opens 48 hours before departure from the airline website.",
        "Hi {name}, the {course} mid-term exam timetable has been published on the student portal. All the best for your preparation.",
        "Your password was changed successfully. If you did not make this change, please contact support through the official website {real}.",
        "The workshop on resume building will be held this Saturday in the seminar hall. Registrations are open on the college website.",
        "Your electricity bill for this month is {amount}. The due date is the 25th. Pay through the official billing app.",
        "Hello {name}, your internship offer letter is attached. Please sign and return it by next Monday.",
        "The {topic} committee will meet tomorrow at 10 AM to finalise the schedule. Agenda is attached.",
        "Your package was delivered today at 2:30 PM. Thank you for shopping with us. Rate your experience in the app.",
        "Dear student, the semester registration portal opens on Monday. Complete your registration before the deadline to avoid a late fee.",
        "Your {brand} security code is 482913. Never share this code with anyone, including our staff.",
        "Hi {name}, congratulations on completing the {course} course. Your certificate is available for download from your dashboard.",
        "The gym will remain closed on Sunday for maintenance. Regular timings resume from Monday.",
        "Your appointment with Dr. Sharma is confirmed for Tuesday at 5 PM. Please arrive 10 minutes early.",
        "Team lunch is planned for Friday at 1 PM in the cafeteria. Please confirm your attendance by Thursday.",
        "Your bank statement for the last quarter is attached as a password-protected PDF. The password is your date of birth in DDMM format.",
        "Reminder: submit your project report draft to your guide by Wednesday for review before the final submission.",
        "Hello {name}, your leave request for two days has been approved by your manager. Enjoy your time off.",
        "The annual tech fest registrations are now open. Students can register for events on the fest website until next week.",
    ]


def fill(template: str) -> str:
    return template.format(
        name=random.choice(NAMES),
        amount=random.choice(AMOUNTS),
        brand=random.choice(BRANDS),
        fake=random.choice(FAKE_DOMAINS),
        real=random.choice(REAL_DOMAINS),
        product=random.choice(PRODUCTS),
        course=random.choice(COURSES),
        topic=random.choice(TOPICS),
    )


def build_rows(per_class: int = 70) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for label, templates in [
        ("spam", spam_templates()),
        ("phishing", phishing_templates()),
        ("legit", legit_templates()),
    ]:
        seen: set[str] = set()
        attempts = 0
        while len(seen) < per_class and attempts < per_class * 30:
            attempts += 1
            text = fill(random.choice(templates))
            if text not in seen:
                seen.add(text)
                rows.append((text, label))
    random.shuffle(rows)
    return rows


def main() -> None:
    rows = build_rows()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for _, label in rows:
        counts[label] = counts.get(label, 0) + 1
    print(f"Wrote {len(rows)} rows to {OUT} -> {counts}")


if __name__ == "__main__":
    main()
