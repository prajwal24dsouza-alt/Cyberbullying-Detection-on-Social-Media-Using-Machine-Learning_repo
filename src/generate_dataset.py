"""
generate_dataset.py
-------------------
Generates a realistic synthetic cyberbullying dataset with 10,000+ social media
posts across multiple categories.  Each post is labelled as one of:

    0 – not_cyberbullying
    1 – gender
    2 – religion
    3 – age
    4 – ethnicity

The generator uses template sentences seeded with realistic slang, hashtags,
mentions, and emoji so that the downstream NLP pipeline encounters the same
noise found in real Twitter / Instagram data.
"""

import csv
import os
import random

# ──────────────────────────────────────────────────────────────────────────────
# Template pools – each list is sampled & combined to produce varied sentences.
# ──────────────────────────────────────────────────────────────────────────────

NOT_CYBERBULLYING = [
    "Just had the best coffee this morning ☕ #blessed",
    "Anyone else excited for the new movie coming out this weekend?",
    "Happy birthday to my best friend! 🎂🎉 Love you so much!",
    "Beautiful sunset today, nature is amazing 🌅",
    "Just finished reading a great book, highly recommend it!",
    "Good morning everyone! Hope you all have a wonderful day 😊",
    "Can't wait for the weekend, planning a hike with friends",
    "Trying out a new recipe tonight, wish me luck! 🍝",
    "Congratulations to everyone who graduated today! 🎓",
    "Love spending time with family, nothing beats it ❤️",
    "Just adopted a puppy from the shelter! Meet Max 🐶",
    "The weather is perfect for a beach day today 🏖️",
    "Studying hard for finals, anyone want to form a study group?",
    "Great game last night! What a comeback by the team!",
    "Just got promoted at work! Hard work pays off 💪",
    "Volunteering at the food bank this weekend, who wants to join?",
    "Music festival was incredible! Best weekend ever 🎵",
    "So proud of my sister for finishing her marathon! 🏃‍♀️",
    "Making homemade pizza tonight, any topping suggestions?",
    "Just planted a garden in my backyard 🌻 #gardening",
    "Road trip with the squad this summer! Can't wait 🚗",
    "Learning to play guitar, any tips for beginners?",
    "The sunrise this morning was absolutely breathtaking",
    "Thankful for all the amazing people in my life 🙏",
    "Just finished a 5K run! Personal best time 🏅",
    "Movie night with friends, what should we watch?",
    "Supporting local businesses today! Found the cutest shop downtown",
    "Finally tried that new restaurant, the food was delicious!",
    "Working on a new art project, can't wait to share it 🎨",
    "Had an amazing time at the concert last night 🎤",
    "Spring cleaning this weekend, time to declutter!",
    "Just booked my dream vacation! ✈️ #travel",
    "Baking cookies for the neighbors 🍪 spreading kindness",
    "Beautiful day for a picnic in the park 🧺",
    "Started learning a new language today! #selfimprovement",
    "Game night with the family was so much fun 🎲",
    "Coffee and a good book, perfect Sunday morning ☕📖",
    "So grateful for my teachers, they changed my life",
    "Trying yoga for the first time, feeling zen 🧘",
    "Community cleanup day was a success! 🌍 #environment",
    "Just watched the best documentary on Netflix",
    "Celebrating 10 years of friendship with my bestie 💕",
    "The autumn leaves are so beautiful this year 🍂",
    "Had a productive day at work, feeling accomplished ✅",
    "Supporting a friend's small business launch today!",
    "Board games and hot chocolate kind of evening 🎯",
    "Morning jog was refreshing, love the early hours 🌄",
    "Just learned to cook my grandmother's recipe 👩‍🍳",
    "Weekend camping trip was exactly what I needed 🏕️",
    "Shoutout to all the healthcare workers out there ❤️",
]

GENDER_BULLY = [
    "girls can't drive, they belong in the kitchen lol",
    "she's way too ugly to be posting selfies like that",
    "women are so emotional and dramatic all the time smh",
    "boys don't cry, man up already you wimp",
    "she should stop pretending she's smart, stick to makeup",
    "all men are trash and that's facts 🗑️",
    "she looks like a man in that outfit, so disgusting",
    "girls who play video games are just doing it for attention",
    "he acts like such a girl, what a loser",
    "women shouldn't be in positions of power, they're too weak",
    "she's only successful because she's pretty, no real talent",
    "real men don't show emotions, stop being so sensitive",
    "she dresses like that because she wants attention from guys",
    "women should know their place and stop talking",
    "he plays with dolls? that's so pathetic for a boy",
    "she thinks she can do a man's job? yeah right 😂",
    "girls are only good for one thing and it's not thinking",
    "grow a pair and stop acting like a little girl",
    "women in sports are a joke, nobody watches them",
    "she got the job because she's a woman, not qualified",
    "men who cook are so feminine it's embarrassing",
    "she's too bossy, women should be more submissive",
    "boys who cry are weak, be a real man",
    "she should focus on finding a husband not a career",
    "women can't handle pressure, they always break down",
]

RELIGION_BULLY = [
    "all muslims are terrorists, they should be deported",
    "Christians are such hypocrites, they're the worst",
    "Jewish people control all the banks and media wake up",
    "Hindus worship cows lmao how stupid can you be",
    "atheists have no morals, they're basically animals",
    "religious people are brainwashed sheep 🐑",
    "Islam is a religion of violence, change my mind",
    "Buddhists are just lazy people who sit around all day",
    "people who pray are wasting their time talking to nothing",
    "your religion is fake and your god doesn't exist",
    "why do Sikhs wear those stupid turbans, look ridiculous",
    "Christians trying to force their beliefs on everyone again",
    "Muslim women are oppressed and backwards",
    "Jewish holidays are just excuses to skip school",
    "Hindus and their weird rituals are so primitive",
    "all religions are cults and believers are delusional",
    "Catholic priests are all the same, disgusting people",
    "your faith makes you stupid and ignorant",
    "missionaries are just colonizers in disguise",
    "religious schools produce the dumbest kids ever",
    "imagine believing in fairy tales in 2024 lol religion",
    "all these religious nuts should be locked up",
    "your religion is responsible for all wars in history",
    "stop shoving your religion down everyone's throat",
    "people who go to church are just pretending to be good",
]

AGE_BULLY = [
    "ok boomer nobody cares about your outdated opinions",
    "old people shouldn't be allowed on social media they're clueless",
    "millennials ruined everything, such a lazy generation",
    "GenZ kids are so soft and entitled it's pathetic",
    "you're too old to understand technology grandpa",
    "teenagers are so dumb they can't do anything right",
    "young people these days have no respect for anyone",
    "old man needs to shut up and retire already",
    "kids today are the worst generation ever born",
    "you're over 40, your opinion is irrelevant now",
    "boomers destroyed the economy and blame young people",
    "little kids shouldn't have opinions on adult matters",
    "she's too old to wear that, dress your age grandma",
    "young people are addicted to phones they're useless",
    "anyone over 50 is basically dead to society",
    "millennials can't even change a tire pathetic generation",
    "GenZ thinks they're special but they're just lazy brats",
    "old people driving should have their licenses revoked",
    "teenagers think they know everything but know nothing",
    "you're 30 and still posting selfies? grow up loser",
    "young adults are all snowflakes who can't handle reality",
    "no one wants to hear from someone your age anymore",
    "your generation is the reason this world is falling apart",
    "too young to vote too dumb to have an opinion",
    "middle aged people trying to be cool are embarrassing",
]

ETHNICITY_BULLY = [
    "go back to your country you don't belong here",
    "all asians look the same can't tell them apart lol",
    "black people are all criminals just look at the statistics",
    "white people have no culture they're so bland and boring",
    "immigrants are stealing all our jobs deport them all",
    "latina women are all so loud and annoying",
    "indians smell bad and eat weird food everyday",
    "native americans should just get over it already",
    "arabs are all terrorists waiting to attack us",
    "mexicans are all illegals they should build the wall higher",
    "asian people are only good at math nothing else",
    "black lives don't matter as much as they think",
    "white people ruined everything they touch throughout history",
    "chinese people eat disgusting things they're so gross",
    "all hispanics are gang members that's just facts",
    "middle eastern people are all backwards and violent",
    "african people are uncivilized and primitive",
    "you people should stay in your own neighborhoods",
    "mixed race people don't belong anywhere confused identity",
    "Pacific islanders are all overweight and lazy people",
    "eastern europeans are all criminals and scammers beware",
    "speak english this is america stop talking in your language",
    "your people are the reason this city went downhill",
    "immigrants bringing their diseases and problems over here",
    "go back where you came from nobody wants you here",
]

# ──── Noise generators ───────────────────────────────────────────────────────

HANDLES = [f"@user{i}" for i in range(1, 200)]
HASHTAGS = [
    "#cyberbullying", "#stopbullying", "#bekind", "#respect",
    "#socialmedia", "#toxic", "#haters", "#drama", "#truth",
    "#facts", "#smh", "#lol", "#viral", "#trending", "#retweet",
]
EMOJIS = list("😂🤣😡🤮🤢💀👎🖕😤🤬😈👹🚫🔥💯😎😒🙄😏👀")
FILLER = [
    "honestly", "tbh", "ngl", "lowkey", "highkey", "fr fr",
    "deadass", "no cap", "bruh", "imo", "just saying",
    "I swear", "like seriously", "can't even",
]


def _add_noise(text: str) -> str:
    """Inject social-media noise into a sentence."""
    parts = []
    # Random mention at start
    if random.random() < 0.3:
        parts.append(random.choice(HANDLES))
    # Filler phrase
    if random.random() < 0.25:
        parts.append(random.choice(FILLER))
    parts.append(text)
    # Trailing hashtag(s)
    if random.random() < 0.35:
        parts.extend(random.sample(HASHTAGS, k=random.randint(1, 3)))
    # Trailing emoji(s)
    if random.random() < 0.3:
        parts.append("".join(random.choices(EMOJIS, k=random.randint(1, 4))))
    return " ".join(parts)


def _augment(text: str) -> str:
    """Minor augmentations: random casing, repeated chars, typos."""
    if random.random() < 0.15:
        text = text.upper()
    if random.random() < 0.1:
        words = text.split()
        if words:
            idx = random.randint(0, len(words) - 1)
            words[idx] = words[idx] + words[idx][-1] * random.randint(1, 3)
            text = " ".join(words)
    return text


# ──── Public API ──────────────────────────────────────────────────────────────

LABEL_MAP = {
    0: "not_cyberbullying",
    1: "gender",
    2: "religion",
    3: "age",
    4: "ethnicity",
}

CATEGORY_POOLS = {
    0: NOT_CYBERBULLYING,
    1: GENDER_BULLY,
    2: RELIGION_BULLY,
    3: AGE_BULLY,
    4: ETHNICITY_BULLY,
}


def generate(n: int = 12000, seed: int = 42) -> list[dict]:
    """Return *n* labelled records as a list of dicts."""
    random.seed(seed)

    # Distribution: ~40 % benign, ~15 % each bully class
    weights = {0: 0.40, 1: 0.15, 2: 0.15, 3: 0.15, 4: 0.15}
    records: list[dict] = []
    for _ in range(n):
        label = random.choices(list(weights.keys()), list(weights.values()))[0]
        base = random.choice(CATEGORY_POOLS[label])
        text = _augment(_add_noise(base))
        records.append({
            "text": text,
            "label": label,
            "label_name": LABEL_MAP[label],
        })
    random.shuffle(records)
    return records


def save_csv(records: list[dict], path: str) -> None:
    """Write records to a CSV file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "label_name"])
        writer.writeheader()
        writer.writerows(records)
    print(f"[✓] Saved {len(records)} records → {path}")


if __name__ == "__main__":
    data = generate(12_000)
    save_csv(data, os.path.join(os.path.dirname(__file__), "..", "data", "raw", "cyberbullying_data.csv"))
