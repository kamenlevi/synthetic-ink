import re, urllib.request, urllib.parse
B = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'
def ls(prefix, delim=''):
    P, out, tok = [], [], None
    while True:
        u = f'{B}/?list-type=2&max-keys=1000&prefix={urllib.parse.quote(prefix)}' + (f'&delimiter={delim}' if delim else '') + (f'&continuation-token={urllib.parse.quote(tok, safe="")}' if tok else '')
        t = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'generic-client'}), timeout=60).read().decode()
        out += [(k, int(s)) for k, s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', t, re.S)]; P += [x for x in re.findall(r'<Prefix>([^<]+)</Prefix>', t) if x != prefix]
        m = re.search(r'<NextContinuationToken>([^<]+)<', t); tok = m.group(1) if m else None
        if not tok: return P, out
