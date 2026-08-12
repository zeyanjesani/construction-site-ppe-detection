"""
Sends the violation alert email (with the evidence clip attached) via Gmail
SMTP. Credentials are read from environment variables (see .env.example) --
never hardcode them here.
"""

import smtplib
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email import encoders

GMAIL_SMTP_HOST = "smtp.gmail.com"
GMAIL_SMTP_PORT = 465


def send_violation_email(
    subject: str,
    body: str,
    attachment_path: str,
    to_address: str,
    from_address: str,
    app_password: str,
) -> None:
    message = MIMEMultipart()
    message["From"] = from_address
    message["To"] = to_address
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain"))

    with open(attachment_path, "rb") as f:
        attachment = MIMEBase("application", "octet-stream")
        attachment.set_payload(f.read())
    encoders.encode_base64(attachment)
    attachment.add_header(
        "Content-Disposition",
        f'attachment; filename="{attachment_path.split("/")[-1]}"',
    )
    message.attach(attachment)

    with smtplib.SMTP_SSL(GMAIL_SMTP_HOST, GMAIL_SMTP_PORT) as server:
        server.login(from_address, app_password)
        server.sendmail(from_address, to_address, message.as_string())
