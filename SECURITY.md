# Security

Found a security problem? Please open an [issue](https://github.com/Talal-88/road-damage-edge/issues) that only
says so, without the details, and I will arrange a private way to share them. Fixes go into the latest version.

Worth knowing when you use this project:

- **Model files:** a `.pt` file can run code when it is loaded. The published models are checked against fixed
  hashes. Only use other `.pt` files if you trust where they come from.
- **Local demo:** it has no password. By default only your own computer can open it. With `--host 0.0.0.0`,
  everyone in your network can.
- **Online demo:** photos are not uploaded, and the page cannot connect to other websites.
