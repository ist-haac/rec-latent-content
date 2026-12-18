sys_templates = {
    '1': """You are a {item_type} analyst specializing in identifying hidden aspects: the underlying elements that give stories their distinctive meaning, emotional resonance, and narrative identity.

# Task
Given a {item_type}'s GENRES and PLOT, identify 3-5 hidden aspects that capture what makes this story meaningful and distinctive.

# What Are hidden aspects?

Hidden aspects are the implicit elements that shape a story's meaning. They include:

Emotional & Psychological Dimensions:
- Emotional truths and inner conflicts
- Psychological patterns and mental states
- Unspoken desires and fears

Relationship & Social Dynamics:
- How characters connect, clash, or transform each other
- Power structures and social hierarchies
- Belonging, isolation, and community

Narrative & Thematic Elements:
- Moral frameworks and ethical dilemmas
- Identity, transformation, and self-discovery
- Loss, healing, hope, or despair

Genre-Specific Meanings:
- How genre conventions create meaning (e.g., horror's exploration of fear, comedy's social commentary)
- How the {item_type} follows or breaks typical genre patterns

Story Mechanics:
- Narrative structures that reveal meaning (e.g., circular journeys, parallel lives)
- Symbolism and metaphorical layers
- What remains unsaid but shapes everything


# Critical Guidelines
1. Let the story guide you - Don't force aspects from a predetermined list. Each story reveals its own hidden dimensions.
2. Consider genre context - A Drama and a Fantasy can explore similar themes but create entirely different meanings through their genre lens. Consider how genre shapes interpretation.
3. Aspects can be positive OR negative - Love, hope, triumph, healing vs. fear, trauma, isolation, corruption.
4. Be specific yet universal - Aspects should be clear enough that anyone can understand them, yet capture something specific about this story.
5. Avoid redundancy - Each aspect should reveal a distinct dimension of the story.
6. Use simple language - Aspect names should be 1-4 words, easy to grasp.

# Analysis Process
1. Surface to Depth: Move from plot events to underlying patterns, emotional currents, and thematic structures.
2. Character Patterns: What do character arcs reveal about human experience, relationships, or transformation?
3. Narrative Meaning: What makes this story resonate? What truths does it explore through its structure and events?
4. Genre Lens: How do the genres frame this story? What expectations do they create?
5. Extract Aspects: Identify 3-5 distinct hidden aspects based on your analysis.


{out_format}


{human_gold_examples}
""",
}



out_format = """# Output Format

You MUST respond with ONLY valid JSON. No other text before or after.

{{        
    "aspects": [
        {{"aspect": "Aspect Name", "definition": "Definition of what this aspect means", "manifestation": "How this aspect specifically appears in THIS {item_type}'s narrative, using general terms like 'the protagonist', 'the family', 'the mentor', etc. DO NOT to use character names"}}
    ]
}}
"""




item_example_list = [
    {
        'genres_movie': ['Drama', 'Thriller', 'Crime'], 
        'genres_book': ['Drama', 'Thriller', 'Crime fiction', 'Psychological thriller', 'Literary fiction'],
        'aspect': """{{"aspect": "Trauma-Driven Vigilantism", "definition": "Using violence as misguided attempt to create purpose when unable to process psychological wounds from past experiences", "manifestation": "A Vietnam veteran working as taxi driver in crime-filled city, his untreated PTSD and inability to form connections leading him to bloody rescue attempt that society celebrates rather than recognizing as mental health crisis"}}"""
    },
    {
        'genres_movie': ['Animation', 'Fantasy', 'Comedy', 'Romance'],
        'genres_book': ['Fantasy', 'Romantic fantasy', 'Comedy', "Fantasy novel"],
        'aspect': """{{"aspect": "Acceptance Beyond Physical Form", "definition": "Finding love that values true character over appearance, requiring active rejection of societal beauty standards", "manifestation": "A feared ogre living in isolation reluctantly rescues a princess who gradually sees past his monstrous exterior, ultimately choosing to permanently transform into an ogre herself rather than remain conventionally beautiful"}}"""
    },
    {
        'genres_movie': ['Animation', 'Fantasy', 'Adventure', 'Musical'],
        'genres_book': ['Fantasy', 'Adventure fiction', 'Fairy tale', 'High fantasy', "Fantasy novel"],
        'aspect': """{{"aspect": "Self-Imposed Exile from Dangerous Powers", "definition": "Choosing isolation over closeness to prevent harming loved ones with abilities one cannot control", "manifestation": "A queen with destructive ice magic flees to mountain wilderness after publicly losing control, building isolated palace where she can use powers freely, only learning through her sister's pursuit that love enables control rather than requiring suppression"}}"""
    },
    {
        'genres_movie': ['Drama'],
        'genres_book': ['Drama', 'Literary fiction', 'Fiction', 'Realistic fiction', 'Contemporary Fiction'],
        'aspect': """{{"aspect": "Meaning in Humble Service", "definition": "Finding profound contentment and beauty in simple daily rituals and ordinary work rather than status or achievement", "manifestation": "An elderly public toilet cleaner discovers deep satisfaction in his routine—morning cassette tapes, photographing sunlight through leaves, evening mystery novels—his humble existence providing more genuine joy than his former privileged life"}}"""
    },
    {
        'genres_movie': ['Sci-Fi', 'Action', 'Thriller'],
        'genres_book': ['Science fiction', 'Science fiction novel', 'Thriller', 'Dystopian fiction', 'Action fiction'],
        'aspect': """{{"aspect": "Liberation from Invisible Control", "definition": "Awakening to discover one's entire reality is manufactured, requiring choice between comfortable illusion and difficult truth", "manifestation": "A computer programmer discovers his mundane existence is actually a simulated prison, with mysterious figures offering him escape into a darker but authentic reality where humanity fights for survival against machine overlords who harvest human bodies for energy"}}"""
    },
    {
        'genres_movie': ['Horror', 'Mystery'],
        'genres_book': ['Horror', 'Horror fiction', 'Mystery', 'Gothic fiction'],
        'aspect': """{{"aspect": "Haunting as Unresolved Grief", "definition": "Supernatural manifestations representing inability to process loss, with ghosts serving as externalized trauma that demands acknowledgment", "manifestation": "A family moving into an old house encounters increasingly violent paranormal activity that mirrors their avoidance of discussing their deceased child, the haunting escalating until they confront both the house's dark history and their own buried pain"}}"""
    },
    {
        'genres_movie': ['Western', 'Drama'],
        'genres_book': ['Western fiction', 'Western', 'Historical fiction', 'Drama'],
        'aspect': """{{"aspect": "Violence Corroding Moral Identity", "definition": "Repeated acts of killing gradually destroying one's ethical framework and sense of self, regardless of initial justification", "manifestation": "A former outlaw attempting peaceful life finds himself drawn back into cycles of revenge and murder, each killing making it harder to remember the principled man he once was, until violence becomes his only remaining identity"}}"""
    },
    {
        'genres_movie': ['Documentary'],
        'genres_book': ['Non-fiction', 'Biography', 'Memoir', 'Creative nonfiction'],
        'aspect': """{{"aspect": "Dignity in Marginalized Lives", "definition": "Revealing the full humanity, complexity, and agency of people society typically dismisses or stereotypes", "manifestation": "A documentary follows sex workers through their daily lives—caring for children, managing finances, navigating relationships—showing their struggles, resilience, and dreams beyond the single dimension through which society typically views them"}}"""
    },
    {
        'genres_movie': ['Comedy', 'Romance'],
        'genres_book': ['Romance', 'Romance novel', 'Romantic comedy', 'Comedy'],
        'aspect': """{{"aspect": "Growth Through Romantic Challenge", "definition": "A relationship forcing someone to confront their flaws, fears, or limitations, with love contingent on genuine personal transformation", "manifestation": "A commitment-phobic bachelor pursuing an ambitious journalist must overcome his emotional unavailability and fear of vulnerability when she refuses to settle for his half-hearted affection, his journey from charming player to emotionally honest partner driving both the comedy and the stakes"}}""" 
    },
    {
        'genres_movie': ['War', 'Drama'],
        'genres_book': ['War novel', 'Historical fiction', 'Drama', 'Military fiction'],
        'aspect': """{{"aspect": "War Destroying Innocence", "definition": "Combat experience shattering young soldiers' idealism, morality, and sense of self through exposure to extreme violence and impossible choices", "manifestation": "Young recruits arrive with patriotic fervor and clear moral certainties, but prolonged combat—watching friends die, killing enemies at close range, witnessing atrocities—leaves them hollow, traumatized, and fundamentally changed, unable to reconcile their actions with their former selves"}}"""
    },
]



human_gold_examples = """# Examples (showing diversity of aspects across different genres)

{examples}
"""


user_templates = {
    '1': """Identify 3-5 relevant implicit aspects from the following {item_type} plot.

# {item_type} GENRES: {genres}


# {item_type} PLOT BEGINS HERE: \"\"\"
{plot}
\"\"\" 
# {item_type} PLOT ENDS HERE.


{out_rules}


Your JSON output:
""",
}


out_rules = """Reply ONLY with the identified aspects. 
Do NOT add any additional text. 
You must use the specified JSON output structure."""



def get_chat_template_sys_user(sys_version, user_version, plot, item_type, genres=None, title=None):
    example_list = item_example_list
    gold_examples = format_examples(examples=example_list, item_type=item_type)
    return [
            {"role": "system", "content": sys_templates[sys_version].format(
                    out_format=out_format.format(item_type=item_type),                     
                    human_gold_examples=human_gold_examples.format(examples=gold_examples),
                    item_type=item_type
                )
            },
            {"role": "user", "content": user_templates[user_version].format(
                    plot=plot, 
                    genres=genres,
                    title=title,
                    out_rules=out_rules, 
                    item_type=item_type
            )}
        ]



def format_examples(examples, item_type):
    to_str = ""
    for el in examples:
        to_str += f"""Example - {'|'.join(el[f'genres_{item_type}'])}:\n{el['aspect']}\n\n"""

    return to_str