## Summary

- What changed and why?

## Verification

- [ ] `python -B -X utf8 -W error::ResourceWarning -m unittest discover -s tests -v` passes with 0 warnings
- [ ] `context-mri audit-mcp --max-schema-tokens 1000 --max-collisions 0 --min-health 95 -- python -B -X utf8 -m context_mri mcp` passes
- [ ] No private local paths, real secrets, or external CDN dependencies introduced
