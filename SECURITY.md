# Security policy

## Supported versions

Only `main` and the latest release of the data get fixes.

## Reporting a vulnerability

**Please don't open a public issue for a security vulnerability.**

Report it through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability):
on the repository's **Security** tab, choose **Report a vulnerability**. Only the maintainers can see the report.

Please include:

- the commit, or the version of the data,
- the recording or file, if it is about the data, and
- what somebody could do with it.

You should get an answer within a week. We'll agree on when to publish it with you, and name you in the advisory unless
you'd rather not be.

## What counts

- **The `memsnav` tool:** an archive or a file that makes it write outside its folder, run code, or accept data that doesn't
  match the manifest.
- **Private information in the data,** such as a name, an e-mail address or a device id that should have been removed. The
  location traces are published on purpose. If one shows something about you that shouldn't be public, report that here,
  too.
- **An error in the data or in the processing** is a normal bug. Please open an issue for it.
