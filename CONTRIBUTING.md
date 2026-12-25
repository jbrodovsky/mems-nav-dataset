# Contributing to MEMS-Nav

Bug reports, questions and pull requests are welcome.

- **Something is wrong with the data or the tool?** Open an issue. Name the recording or trajectory, the columns and the
  rows.
- **You want to add recordings or change how the data are processed?** Open an issue first. Both change the published
  release and the numbers in the paper.
- **A security problem, or private information in the data?** Follow [SECURITY.md](SECURITY.md), and don't open a public
  issue.

## Before you open a pull request

You need [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just). Run what CI runs:

```bash
just ci
```

Keep each pull request to one change, and say how you checked it. Don't commit data: this repository holds only the code
and the paper.

Everyone who takes part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

Contributions to the code are under the [MIT license](LICENSE), and those to the data and the paper under
[CC BY 4.0](LICENSE-DATA).
