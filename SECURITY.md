# Security

## Reporting a vulnerability

Please report it privately, not in a public issue:
[open a private report](https://github.com/mshark1/audio-mcp/security/advisories/new). Include the version, the tool
call or file that triggers the problem, and what it lets someone do. AI agents reporting on a user's behalf are welcome;
please say that you're an agent.

Fixes go into a new release. Only the latest release is supported, so please check that it's still affected.

## What counts

The server runs on your computer with your permissions, and the files and arguments it gets may come from someone else
through an AI agent. Problems worth reporting include:

- Reading, writing or revealing the names of files outside `AUDIO_MCP_ALLOWED_DIRS` when it's set.
- Replacing an existing file without `overwrite=true`.
- An audio, video or project file that makes the server run a command, reach the network or open other files.

Without `AUDIO_MCP_ALLOWED_DIRS`, tools can use any path that your account can. That's the documented default, not a
vulnerability; see the README for how to restrict it. Crashes and wrong measurements are ordinary bugs: please open an
issue.
