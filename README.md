# Sports Quiz Agent

A production-ready Python application that generates AI-powered sports quizzes using a combination of historical facts, vector search, and live sports news context.

## Project Overview

Sports Quiz Agent is a Streamlit-based application that helps users generate engaging multiple-choice quiz questions for different sports. The app retrieves relevant context from a local ChromaDB vector database and live DuckDuckGo news results, then uses an OpenAI or Gemini model to generate high-quality quiz content.

## Features

- Generate multiple-choice quiz questions for popular sports
- Use historical facts stored locally in ChromaDB
- Incorporate live sports news context from DuckDuckGo Search
- Support both OpenAI and Gemini API providers
- Display retrieved context in an expandable panel
- Preserve the generated quiz in Streamlit session state

## Technologies

- Python 3.11
- Streamlit
- ChromaDB
- Sentence Transformers
- DuckDuckGo Search
- OpenAI SDK
- python-dotenv

## Folder Structure

```text
sports-quiz-agent/
├── app.py
├── README.md
├── requirements.txt
├── .env
├── data/
│   └── sports_facts.json
├── chroma_db/
└── src/
    ├── __init__.py
    ├── config.py
    ├── database.py
    ├── search.py
    └── generator.py
```

## Installation

1. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root and add one of the following:

```env
OPENAI_API_KEY=your_openai_api_key
```

or

```env
GEMINI_API_KEY=your_gemini_api_key
```

## Running the Application

Start the Streamlit app with:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Example Output

A generated quiz may look like this:

```text
Question: Which country won the FIFA World Cup in 2018?
Options:
A. Brazil
B. Germany
C. France
D. Argentina
Correct Answer: France
Explanation: France won the 2018 FIFA World Cup by defeating Croatia in the final.
```

## Future Improvements

- Add user authentication and saved quiz history
- Support more sports and difficulty levels
- Improve prompt quality for better grounded questions
- Add evaluation metrics for quiz accuracy and relevance
- Introduce a quiz-taking mode for end users
