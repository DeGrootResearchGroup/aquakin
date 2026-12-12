The flowsheet editor (`aquakin-ui`) now answers only the page it opened. Its
server already listened only on 127.0.0.1, but any program or other user on the
computer, and possibly a web page open in your browser, could connect to it and
drive the editor, including saving over any file you can write. Each launch now
makes a random secret that the page must present, and the server refuses
requests addressed to another host name or sent from another site. With
`--no-browser`, open the address the editor prints, which includes the secret;
a page reloaded in the browser must be opened from that address again.
