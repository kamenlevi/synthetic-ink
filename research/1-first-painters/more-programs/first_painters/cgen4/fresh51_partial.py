"""Report-only count: letters on the never-used windows with 30-60 % papyrus, same overlap rules as fresh51.py. Counts only letters whose box is on papyrus-bearing windows; writes nothing."""
import re
s = open('LABS/first_painters/code/cgen4/fresh51.py').read(); s = s.replace('cov < .6', 'not (.3 <= cov < .6)'); s = re.sub(r"p = f'\{FS\}/data/cgen51.*", '', s, flags=re.S); exec(compile(s, 'partial', 'exec'))
