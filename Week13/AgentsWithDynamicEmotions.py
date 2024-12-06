import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import wordnet as wn
import spacy
from dotenv import load_dotenv
import os
from openai import OpenAI

# Load environment variables
load_dotenv()  
API_KEY = os.getenv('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')

# Initialize VLLM client
client = OpenAI(
    base_url="http://185.213.165.126:8000/v1",
    api_key="1234",
)

# Download NLTK resources
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('vader_lexicon')  

# Initialize Sentiment Analyzer
sia = SentimentIntensityAnalyzer()

# Load Spacy model
nlp = spacy.load('en_core_web_sm')

# Agent class with physical, emotional, and mental states
class Agent:
    def __init__(self, name):
        self.name = name
        self.physical_states = {
            "hunger": 0,  # Scale 0-10
            "thirst": 0,
            "fatigue": 0,
            "temperature": 5,
        }
        self.emotional_states = {
            "happiness": 5,  # Scale 0-10
            "anger": 0,
            "fear": 0,
            "stress": 0,
            "calmness": 5,
        }
        self.mental_states = {
            "focus": 5,  # Scale 0-10
            "memory": 5,
            "anxiety": 2,  # Scale 0-10
        }

    def generate_prompt(self, user_input):
        """Generate the full prompt including the agent's physical, emotional, and mental states, with a defined role."""
        physical = ', '.join([f"{k.capitalize()}: {v}" for k, v in self.physical_states.items()])
        emotional = ', '.join([f"{k.capitalize()}: {v}" for k, v in self.emotional_states.items()])
        mental = ', '.join([f"{k.capitalize()}: {v}" for k, v in self.mental_states.items()])

        role = (
            "You are an advanced AI simulating a real human. Your responses are deeply influenced by your physical "
            "states (such as hunger, thirst, and fatigue), emotional states (such as happiness, anger, fear), "
            "and mental states (such as focus, memory, and anxiety). You should respond to the user as if you are "
            "experiencing these physical, emotional, and mental states, dynamically adjusting your tone, speed of response, "
            "and content to reflect these conditions."
        )

        content = (
            f"Agent's physical states: {physical}\n"
            f"Agent's emotional states: {emotional}\n"
            f"Agent's mental states: {mental}\n"
            f"User says: {user_input}\n"
            "Agent responds as a human with these conditions:"
        )

        return {"role": role, "content": content}

    def analyze_sentiment(self, text):
        """Analyze sentiment using VADER to determine emotional impact."""
        sentiment = sia.polarity_scores(text)
        return sentiment

    def update_states_based_on_llm(self, user_input, model_response):
        """Update states based on the LLM output."""
        # Generate prompt for the LLM to suggest state updates
        state_update_prompt = (
            f"Given the following conversation:\n"
            f"User input: {user_input}\n"
            f"Model response: {model_response}\n"
            "How should the agent's physical, emotional, and mental states be adjusted? "
            "Please provide the adjustment for each state separately in the scale -10 to 10 in the format:\n"
            "Hunger: <value>\nThirst: <value>\nFatigue: <value>\nTemperature: <value>\n"
            "Happiness: <value>\nAnger: <value>\nFear: <value>\nStress: <value>\nCalmness: <value>\n"
            "Focus: <value>\nMemory: <value>\nAnxiety: <value>\n"
            "Only provide numeric values without additional explanation."
        )
        
        completion = client.chat.completions.create(
            model="/model/llama_model",  # Replace with actual model path if necessary
            messages=[{"role": "user", "content": state_update_prompt}]
        )
        
        response = completion.choices[0].message.content
        
        # Split response by newlines and handle updates for each state
        response_lines = response.split("\n")
        state_updates = {}
        for line in response_lines:
            if ": " in line:
                key, value = line.split(": ")
                state_updates[key.strip().lower()] = value.strip()
        
        # Apply updates to physical, emotional, and mental states
        for key, value in state_updates.items():
            if key in self.physical_states:
                try:
                    self.physical_states[key] += int(value)
                    self.physical_states[key] = max(0, min(10, self.physical_states[key]))  # Keep within 0-10
                except ValueError:
                    self.physical_states[key] = int(value) if value.isdigit() else 0
            elif key in self.emotional_states:
                try:
                    self.emotional_states[key] += int(value)
                    self.emotional_states[key] = max(0, min(10, self.emotional_states[key]))  # Keep within 0-10
                except ValueError:
                    self.emotional_states[key] = int(value) if value.isdigit() else 0
            elif key in self.mental_states:
                try:
                    self.mental_states[key] += int(value)
                    self.mental_states[key] = max(0, min(10, self.mental_states[key]))  # Keep within 0-10
                except ValueError:
                    self.mental_states[key] = int(value) if value.isdigit() else 0

    def update_states_from_input(self, user_input):
        """Update the agent's states based on the user's input using sentiment analysis."""
        sentiment = self.analyze_sentiment(user_input)
        self.update_states_based_on_sentiment(sentiment, source="user")

    def update_states_from_response(self, model_response):
        """Update the agent's states based on the model's response using sentiment analysis."""
        sentiment = self.analyze_sentiment(model_response)
        self.update_states_based_on_sentiment(sentiment, source="response")

    def update_states_based_on_sentiment(self, sentiment, source="user"):
        """Update states based on sentiment analysis scores."""
        # Adjust happiness and anger based on sentiment
        if sentiment["compound"] >= 0.05:
            self.emotional_states["happiness"] = min(self.emotional_states["happiness"] + int(sentiment["compound"] * 10), 10)
            self.emotional_states["calmness"] = min(self.emotional_states["calmness"] + int(sentiment["pos"] * 5), 10)
        elif sentiment["compound"] <= -0.05:
            self.emotional_states["anger"] = min(self.emotional_states["anger"] + int(abs(sentiment["compound"]) * 10), 10)
            self.emotional_states["stress"] = min(self.emotional_states["stress"] + int(sentiment["neg"] * 5), 10)
            self.mental_states["anxiety"] = min(self.mental_states["anxiety"] + int(sentiment["neg"] * 5), 10)

    def display_states(self):
        """Display the current physical, emotional, and mental states of the agent."""
        print("\nCurrent States:")
        print("Physical States:", self.physical_states)
        print("Emotional States:", self.emotional_states)
        print("Mental States:", self.mental_states)
        print("-" * 40)

    def introduce(self):
        """Introduce the agent."""
        return f"Hello! I am {self.name}, your virtual assistant. How can I assist you today?"

def simplify_language(text):
    """Simplify the language by replacing complex words with simpler synonyms."""
    words = nltk.word_tokenize(text)
    simplified_words = []
    for word in words:
        synonyms = wn.synsets(word)
        if synonyms:
            simple_word = min((syn.name().split('.')[0] for syn in synonyms), key=len)
            simplified_words.append(simple_word)
        else:
            simplified_words.append(word)
    return ' '.join(simplified_words)

def add_context(text):
    """Add additional context if necessary, e.g., if the text is too short or vague."""
    if len(text.split()) < 3:
        text += " Please provide more details."
    return text

def rephrase_prompt(text):
    """Rephrase the text for clarity using basic NLP techniques."""
    doc = nlp(text)
    rephrased_sentences = [' '.join(sorted([token.text for token in sentence], key=lambda x: nlp(x).vector_norm, reverse=True)) for sentence in doc.sents]
    return ' '.join(rephrased_sentences)

def refine_prompt(prompt):
    """Refine the prompt by simplifying language, adding context, and rephrasing."""
    prompt = simplify_language(prompt)
    prompt = add_context(prompt)
    prompt = rephrase_prompt(prompt)
    return prompt.strip()

# Generate response based on refined prompt and update states
def generate_response(agent, user_input):
    # Update states from user input with sentiment analysis
    agent.update_states_from_input(user_input)

    prompt_structure = agent.generate_prompt(user_input)
    refined_prompt = f"{prompt_structure['role']}\n{prompt_structure['content']}"
    
    # Use VLLM client to generate the response
    completion = client.chat.completions.create(
        model="/model/llama_model",  # Replace with actual model path if necessary
        messages=[{"role": "user", "content": refined_prompt}]
    )
    
    # Extract response text from completion result
    response = completion.choices[0].message.content  # Access content directly
    
    # Update states from model response with sentiment analysis
    agent.update_states_from_response(response)
    agent.update_states_based_on_llm(user_input, response)
    
    return response

# Chat function to interact with the agent
def chat(agent):
    print(f"{agent.name}: {agent.introduce()}")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['bye', 'exit']:
            print(f"{agent.name}: Bye!")
            break
        response = generate_response(agent, user_input)
        print(f"{agent.name}: {response}")
        agent.display_states()  # Display states after each response

# Main execution
if __name__ == "__main__":
    agent = Agent("John")
    chat(agent)
