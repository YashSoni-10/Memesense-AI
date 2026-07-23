"""
RAG Knowledge Base for MemeSense AI.

Contains subreddit knowledge documents used by the Pinecone vector store
for semantic similarity-based subreddit routing.
"""

from langchain_core.documents import Document


def get_subreddit_documents():
    """
    Returns a list of LangChain Document objects, each describing a subreddit.

    Each document has:
      - page_content: Rich natural-language description of the subreddit's
        topics, vibe, and typical user scenarios.
      - metadata: subreddit name and category for routing.
    """
    return [
        # --- Tech / Programming ---
        Document(
            page_content=(
                "Programming, coding, software development, bugs, errors, "
                "debugging, Python, Java, JavaScript, C++, HTML, CSS, Git, "
                "GitHub, stack overflow, compiler errors, IDE, API, backend, "
                "frontend, DevOps, Linux, terminal, command line, open source, "
                "code review, pull request, merge conflict, deploy, server, "
                "database, SQL, algorithms, data structures, recursion, "
                "segmentation fault, null pointer, syntax error, framework, "
                "React, Node.js, Docker, Kubernetes, CI/CD, unit testing"
            ),
            metadata={"subreddit": "ProgrammerHumor", "category": "tech"},
        ),
        Document(
            page_content=(
                "Linux operating system, open source software, Ubuntu, Fedora, "
                "Arch Linux, Debian, terminal commands, bash scripting, kernel, "
                "distro hopping, package manager, sudo, root access, command "
                "line interface, vim vs emacs, tiling window manager, penguin, "
                "GNU, system administration, server management"
            ),
            metadata={"subreddit": "linuxmemes", "category": "tech"},
        ),

        # --- Animals / Cute ---
        Document(
            page_content=(
                "Cats, dogs, puppies, kittens, cute animals, adorable pets, "
                "fluffy, furry friends, rescue animals, pet adoption, animal "
                "videos, baby animals, hamsters, bunnies, rabbits, parrots, "
                "wholesome animal moments, pet owner life, good boy, treats, "
                "belly rubs, zoomies, cuddles, snuggles, paws"
            ),
            metadata={"subreddit": "aww", "category": "animals"},
        ),
        Document(
            page_content=(
                "Silly animals, funny animal behavior, derpy pets, clumsy cats, "
                "dogs being weird, animal fails, confused animals, dramatic "
                "pets, animals doing human things, unexpected animal reactions, "
                "goofy animal expressions"
            ),
            metadata={"subreddit": "AnimalsBeingDerps", "category": "animals"},
        ),

        # --- School / Education ---
        Document(
            page_content=(
                "School, college, university, exams, studying, homework, "
                "assignments, professor, teacher, lecture, grades, GPA, "
                "student life, campus, dorm, textbooks, tuition, deadline, "
                "procrastination, group project, finals week, midterms, "
                "graduation, thesis, dissertation, academic, semester, "
                "scholarship, class schedule, all-nighter, library"
            ),
            metadata={"subreddit": "school_memes", "category": "education"},
        ),
        Document(
            page_content=(
                "College life, university experience, fraternity, sorority, "
                "dorm room, campus food, college parties, freshman year, "
                "senior year, major, minor, degree, college debt, student "
                "loans, roommate, college application, acceptance letter"
            ),
            metadata={"subreddit": "college", "category": "education"},
        ),

        # --- Work / Career ---
        Document(
            page_content=(
                "Work, job, career, boss, manager, office, corporate, "
                "meeting, salary, paycheck, promotion, raise, coworker, "
                "colleague, email, deadline, overtime, nine to five, cubicle, "
                "remote work, work from home, toxic workplace, resignation, "
                "quitting, fired, hired, interview, resume, LinkedIn, "
                "work-life balance, Monday, weekend, Friday"
            ),
            metadata={"subreddit": "antiwork", "category": "work"},
        ),
        Document(
            page_content=(
                "Workplace reform, fair wages, labor rights, unions, "
                "employee rights, work conditions, living wage, minimum wage, "
                "corporate greed, hustle culture, burnout, exploitation, "
                "work reform movement, job market, unemployment"
            ),
            metadata={"subreddit": "WorkReform", "category": "work"},
        ),

        # --- Gaming ---
        Document(
            page_content=(
                "Video games, gaming, gamer, PC gaming, console, Xbox, "
                "PlayStation, Nintendo, Steam, online multiplayer, single "
                "player, RPG, FPS, battle royale, open world, indie games, "
                "lag, respawn, NPC, boss fight, raid, loot, grinding, "
                "speedrun, esports, controller, keyboard and mouse, "
                "Minecraft, Fortnite, GTA, Elden Ring, Zelda, Mario"
            ),
            metadata={"subreddit": "gaming", "category": "gaming"},
        ),
        Document(
            page_content=(
                "Gaming memes, gamer humor, relatable gaming moments, rage "
                "quit, clutch plays, noob moments, pay to win, microtransactions, "
                "gaming addiction, one more game, loading screen, game glitches, "
                "gaming setup, RGB lights, gaming chair"
            ),
            metadata={"subreddit": "gamingmemes", "category": "gaming"},
        ),

        # --- Food ---
        Document(
            page_content=(
                "Food, cooking, recipe, baking, chef, restaurant, kitchen, "
                "pizza, burger, sushi, pasta, tacos, breakfast, lunch, dinner, "
                "snack, midnight snack, hungry, appetite, delicious, tasty, "
                "food delivery, takeout, meal prep, diet, cheat meal, "
                "comfort food, junk food, healthy eating, foodie, gourmet"
            ),
            metadata={"subreddit": "FoodMemes", "category": "food"},
        ),
        Document(
            page_content=(
                "Home cooking, recipes, meal preparation, kitchen fails, "
                "cooking disasters, baking fails, recipe attempts, cooking "
                "tips, chef at home, culinary arts, food presentation, "
                "seasoning, spices, grilling, barbecue, slow cooker"
            ),
            metadata={"subreddit": "cooking", "category": "food"},
        ),

        # --- Fitness ---
        Document(
            page_content=(
                "Gym, workout, exercise, fitness, gains, muscles, protein, "
                "bodybuilding, weightlifting, squat, deadlift, bench press, "
                "cardio, running, treadmill, leg day, arm day, chest day, "
                "personal trainer, gym bro, pre-workout, post-workout, "
                "gains, shredded, bulking, cutting, six pack, abs"
            ),
            metadata={"subreddit": "GymMemes", "category": "fitness"},
        ),
        Document(
            page_content=(
                "Physical fitness, health, wellness, marathon, yoga, "
                "stretching, flexibility, HIIT, CrossFit, home workout, "
                "body transformation, before and after, motivation, "
                "discipline, consistency, rest day, recovery, injury"
            ),
            metadata={"subreddit": "fitness", "category": "fitness"},
        ),

        # --- Relationships ---
        Document(
            page_content=(
                "Relationship, dating, girlfriend, boyfriend, crush, love, "
                "romance, heartbreak, breakup, ex, texting, first date, "
                "anniversary, valentine, couple goals, long distance, "
                "single life, flirting, friendzone, marriage, proposal, "
                "wedding, partner, spouse, arguing, making up, jealousy"
            ),
            metadata={"subreddit": "relationshipmemes", "category": "relationships"},
        ),
        Document(
            page_content=(
                "Online dating, dating apps, Tinder, Bumble, Hinge, swipe "
                "right, swipe left, match, first message, pickup lines, "
                "blind date, speed dating, situationship, talking stage, "
                "red flags, green flags, ghosting, breadcrumbing"
            ),
            metadata={"subreddit": "dating", "category": "relationships"},
        ),

        # --- Positive Vibes ---
        Document(
            page_content=(
                "Wholesome, heartwarming, happy, joy, love, kindness, "
                "gratitude, blessed, grateful, positive vibes, feel good, "
                "smile, uplifting, inspiring, faith in humanity restored, "
                "good news, acts of kindness, supportive, encouraging, "
                "proud, accomplishment, celebration, victory, success"
            ),
            metadata={"subreddit": "wholesomememes", "category": "positive"},
        ),
        Document(
            page_content=(
                "Made me smile, happy moments, unexpected kindness, "
                "heartwarming stories, good people, random acts of kindness, "
                "beautiful moments, emotional, tears of joy, touching, "
                "uplifting news, positive stories, faith in humanity"
            ),
            metadata={"subreddit": "MadeMeSmile", "category": "positive"},
        ),

        # --- Negative Vibes ---
        Document(
            page_content=(
                "Sad, depressed, depression, anxiety, tired, exhausted, "
                "lonely, alone, hopeless, overwhelmed, stressed, crying, "
                "insomnia, cant sleep, mental health, self deprecating humor, "
                "existential crisis, nihilism, dark humor, pain, suffering, "
                "emptiness, burnout, giving up, rock bottom"
            ),
            metadata={"subreddit": "2meirl4meirl", "category": "negative"},
        ),
        Document(
            page_content=(
                "Relatable depression memes, me in real life, everyday "
                "struggles, mundane life, introvert life, social anxiety, "
                "awkward moments, overthinking, procrastination, existential "
                "dread, quarter life crisis, adulting is hard"
            ),
            metadata={"subreddit": "me_irl", "category": "negative"},
        ),

        # --- General ---
        Document(
            page_content=(
                "General memes, funny, humor, relatable, viral, trending, "
                "daily memes, internet culture, pop culture, current events, "
                "random humor, shitposting, reaction memes, template memes, "
                "normie memes, classic memes, mainstream humor"
            ),
            metadata={"subreddit": "memes", "category": "general"},
        ),
        Document(
            page_content=(
                "Dank memes, edgy humor, surreal memes, deep fried memes, "
                "ironic memes, meta humor, niche memes, absurd comedy, "
                "internet inside jokes, copypasta, cursed content, "
                "meme culture, dankness, spicy memes"
            ),
            metadata={"subreddit": "dankmemes", "category": "general"},
        ),
    ]
