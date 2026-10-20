# Sample corpus: FastAPI docs

- Source: https://github.com/fastapi/fastapi, tag `0.155.0`, commit `d76f69b2f8d194c189b174cf9595db798ccbe4d1`
- License: MIT, see `FASTAPI_LICENSE`
- Contents: `docs/en/docs/{tutorial,advanced,deployment,how-to}` plus 10 top-level concept pages (117 files).
  Left out: release notes, auto-generated `reference/` stubs, and community/meta pages.
- Code examples from `docs_src/` are inlined in place of `{* ... *}` includes; heading anchors `{ #id }` are stripped,
  and long inline base64 blobs become `<base64 data omitted>`.
- Rebuild: see the docstring in `scripts/vendor_fastapi.py`.
