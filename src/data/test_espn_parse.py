import re
import os

CONTENT_FILE = "/home/abdullahkah/.gemini/antigravity/brain/0d733e82-be74-475e-b532-f75f7c0b7a48/.system_generated/logs/../../.system_generated/steps/915/content.md"

# Let's locate the file correctly
# Since App Data Directory is /home/abdullahkah/.gemini/antigravity, let's search for content.md there
possibilities = [
    "/home/abdullahkah/.gemini/antigravity/brain/0d733e82-be74-475e-b532-f75f7c0b7a48/.system_generated/steps/915/content.md",
    # If the step number changes, let's search recursively in steps
]

path = None
for p in possibilities:
    if os.path.exists(p):
        path = p
        break

if not path:
    # Let's search recursively in App Data Dir
    import glob
    found = glob.glob("/home/abdullahkah/.gemini/antigravity/**/content.md", recursive=True)
    if found:
        path = found[0]

if not path:
    print("Could not locate content.md!")
    exit(1)

print(f"Reading from {path}...")

with open(path, "r", encoding="utf-8") as f:
    text = f.read()

# Regex to clean markdown links: [text](url) -> text
def clean_markdown_links(s):
    # E.g., [Álex Padilla](http://...) -> Álex Padilla
    # Repeat to handle nested structures or multiple links
    while True:
        new_s = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', s)
        if new_s == s:
            break
        s = new_s
    return s

# Pattern to find team headings
# E.g. ## [Mexico](https://www.espn.com/soccer/team?id=203) or [South Korea](https://www.espn.com/soccer/team?id=451)
team_heading_pat = re.compile(r'(?:##\s*)?\[([^\]]+)\]\((https?://(?:www\.)?espn\.com/soccer/team[^\)]*)\)')

lines = text.split("\n")
current_team = None
squads = {}

for line in lines:
    line = line.strip()
    if not line:
        continue
        
    # Check for team heading
    m = team_heading_pat.match(line)
    if m:
        current_team = m.group(1).strip()
        squads[current_team] = {
            "Goalkeepers": [],
            "Defenders": [],
            "Midfielders": [],
            "Forwards": []
        }
        continue
        
    if current_team:
        # Check if this is a position line
        pos = None
        for p in ["Goalkeepers", "Defenders", "Midfielders", "Forwards"]:
            if line.startswith(f"{p}:"):
                pos = p
                break
                
        if pos:
            # Extract player list part
            player_list_str = line[len(pos)+1:].strip()
            if not player_list_str:
                continue
                
            # Clean markdown links
            cleaned_str = clean_markdown_links(player_list_str)
            
            # Split by comma (we must be careful about commas inside parentheses, but players are separated by commas)
            # E.g., "Padilla (Athletic Club), Rodríguez (Tijuana)"
            # A simple split by ',' is usually fine, but let's write a robust splitter
            parts = []
            current_part = []
            paren_count = 0
            for char in cleaned_str:
                if char == '(':
                    paren_count += 1
                elif char == ')':
                    paren_count -= 1
                elif char == ',' and paren_count == 0:
                    parts.append("".join(current_part).strip())
                    current_part = []
                    continue
                current_part.append(char)
            if current_part:
                parts.append("".join(current_part).strip())
                
            for p_str in parts:
                if not p_str:
                    continue
                # Split player name and club
                # E.g. "Guillermo Ochoa (AEL Limassol)" or "Raúl Rangel (Chivas)"
                # Let's match: name and (club)
                # Some might have no club: "Player Name"
                m_player = re.match(r'^([^(]+?)(?:\s*\(([^)]+)\))?$', p_str)
                if m_player:
                    name = m_player.group(1).strip()
                    club = m_player.group(2).strip() if m_player.group(2) else "Unknown"
                    squads[current_team][pos].append((name, club))
                else:
                    squads[current_team][pos].append((p_str, "Unknown"))

# Print some parsed squads to verify
for team in sorted(squads.keys())[:5]:
    sq = squads[team]
    total_players = sum(len(lst) for lst in sq.values())
    print(f"\nTeam: {team} (Total Players: {total_players})")
    for pos, players in sq.items():
        if players:
            print(f"  {pos} ({len(players)}): {players[:3]}...")
