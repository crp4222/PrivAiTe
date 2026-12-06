"""What follows a credential field is not always the credential.

Measured on 0.8.3: `password = None`, `def login(user, password=None):`,
`api_key: "${OPENAI_API_KEY}"` and `password = os.environ["DB_PASSWORD"]` were
all reported as secrets. With the shipped `SECRET: redact` an agent then read
`password = [SECRET]` instead of its own source and wrote that back into the
file. A reference, a constant, a type or an expression stands for the secret or
produces it: only a literal value is one.
"""

from __future__ import annotations

import pytest

from privaite.pii.recognizer_secret import StructuredSecretRecognizer


def secrets(text: str) -> list[str]:
    found = StructuredSecretRecognizer().analyze(text, ["SECRET"])
    return [text[start:end] for start, end in sorted({(r.start, r.end) for r in found})]


@pytest.mark.parametrize(
    "line",
    [
        # A reference to the secret, in a shell, a template or a config file.
        "password: ${{ secrets.GITHUB_TOKEN }}",
        "password: {{ .Values.db.password }}",
        "refresh_token={{REFRESH_TOKEN}}",
        'api_key: "${OPENAI_API_KEY}"',
        "api_key: ${OPENAI_API_KEY}",
        "POSTGRES_PASSWORD: $POSTGRES_PASSWORD",
        "password: %DB_PASSWORD%",
        "DB_PASS=$DB_PASS",
        'MYSQL_PWD="${MYSQL_PWD}"',
        "DB_PASSWORD='$DB_PASSWORD'",
        "'password' => $password,",
        "password = $this->password;",
        # A YAML tag before the value.
        "password: !vault |",
        "password: !Ref DbPassword",
        # A placeholder in documentation.
        "api_key: YOUR_API_KEY",
        'api_key = "your-api-key"',
        "client_secret: <your-client-secret>",
        "ADMIN_PASSWORD=<admin_password>",
        'password = "<your password>"',
        # A constant or a type.
        "password = None",
        "password=None,",
        "password: null",
        '"Password": null,',
        "password: undefined,",
        "def login(user, password=None):",
        "def login(user: str, password: str) -> bool:",
        "password: str = Field(default=None)",
        "password: string;",
        "api_key: Optional[str] = None",
        # Code that produces the value.
        'password = os.environ["DB_PASSWORD"]',
        'api_key = os.getenv("OPENAI_API_KEY")',
        "password = getpass.getpass()",
        "password = Some(",
        "password = CharField(widget=PasswordInput)",
        'std::string password = root["pw"];',
        "auth_token = Config::get('token')",
        "final StringCredentialValue password = new StringCredentialValue(x);",
        "password = await prompt()",
        # A member whose name says it holds the secret.
        "api_key=settings.api_key,",
        "password: credentials.password,",
        "password: process.env.REDSHIFT_PASSWORD",
        "passwd = config.connect_kwargs.password",
        # The argument forwarded under its own name.
        "client_secret=client_secret)",
        "connect(user=user, password=password, host=h)",
        "\t\tPassword:     password,",
    ],
)
def test_a_reference_or_code_after_a_credential_field_is_not_reported(line):
    assert secrets(line) == []


@pytest.mark.parametrize(
    "uri",
    [
        "const url = `postgres://${obj.username}:${obj.password}@db/app`",
        "DATABASE_URL=postgres://app:$PGPASSWORD@db:5432/app",
        "amqp://guest:%RABBIT_PASSWORD%@queue",
    ],
)
def test_a_reference_in_uri_userinfo_is_not_reported(uri):
    assert secrets(uri) == []


@pytest.mark.parametrize(
    ("line", "value"),
    [
        ('password: "hunter2-Real-Value-99"', "hunter2-Real-Value-99"),
        ("password = hunter2", "hunter2"),
        # Weak and default passwords are passwords.
        ("password=changeme", "changeme"),
        ("password: admin", "admin"),
        ("POSTGRES_PASSWORD=password", "password"),
        ("password=password", "password"),
        ("{user: derek, password: foo}", "foo}"),
        # A literal next to a reference, or a default inside one.
        ('api_key: "${PREFIX}hunter2"', "${PREFIX}hunter2"),
        ("DB_PASS=${DB_PASS:-changeme}", "${DB_PASS:-changeme}"),
        # Values that only look like code. The first one is a labeled password
        # of the benchmark (Gretel finance) that 0.8.4 stopped reporting.
        ("- Password: Ot(_sQgO!4U (field 11)", "Ot(_sQgO!4U"),
        ("password: Pa55(w0rd", "Pa55(w0rd"),
        ("password: $uperman1", "$uperman1"),
        ("password: <3mylove>", "<3mylove>"),
        ("PASSWORD=!QAZ2wsx", "!QAZ2wsx"),
        ("api_key: your_k3y_99", "your_k3y_99"),
        ("'password' => 'hunter2-Real'", "hunter2-Real"),
        ("password: P4ss.w0rd", "P4ss.w0rd"),
        ("password=demo42.secret", "demo42.secret"),
        ("password: $ecret-99", "$ecret-99"),
        ("password: null0", "null0"),
        ("passwd = str0ng", "str0ng"),
        ('password = "None"', "None"),
        ("password: Tr0ub4dor&3", "Tr0ub4dor&3"),
        # A member whose name says nothing about a secret.
        ("api_key = user.name", "user.name"),
        ("redis://:s3cretpw@cache:6379", "s3cretpw"),
        ("client_secret: 9f8e7d6c5b4a", "9f8e7d6c5b4a"),
    ],
)
def test_a_literal_value_is_still_reported(line, value):
    assert secrets(line) == [value]
