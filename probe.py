import urllib.request
import re

req = urllib.request.Request(
    'https://new.kenyalaw.org/judgments/KESC/',
    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
)
html = urllib.request.urlopen(req).read().decode('utf-8')

links = re.findall(r'href="(/akn/[^"]+|/judgments/[^"]+)"', html)
unique = sorted(set(links))
print("=== JUDGMENT/AKN LINKS ===")
for l in unique[:50]:
    print(l)

# Also check legislation page
req2 = urllib.request.Request(
    'https://new.kenyalaw.org/legislation/',
    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
)
html2 = urllib.request.urlopen(req2).read().decode('utf-8')
links2 = re.findall(r'href="(/akn/[^"]+|/legislation/[^"]+)"', html2)
unique2 = sorted(set(links2))
print("\n=== LEGISLATION LINKS ===")
for l in unique2[:30]:
    print(l)
