import pandas as pd

# 🧠 Master Dataset of Common, Modern, and Rare Jobs
jobs_data = [
    # --- COMMON IT & BUSINESS JOBS ---
    {"Job_Title": "Software Engineer", "Skills_Required": "Python Java C++ SQL Git Data Structures Algorithms"},
    {"Job_Title": "Data Analyst", "Skills_Required": "Excel SQL Python Tableau PowerBI Statistics Data Cleaning"},
    {"Job_Title": "Web Developer", "Skills_Required": "HTML CSS JavaScript React Node.js MongoDB Express"},
    {"Job_Title": "Marketing Manager",
     "Skills_Required": "SEO SEM Content Marketing Google Analytics Social Media Campaign Management"},
    {"Job_Title": "HR Specialist",
     "Skills_Required": "Recruitment Employee Relations Payroll Communication Conflict Resolution"},

    # --- MODERN & HIGH-GROWTH JOBS ---
    {"Job_Title": "Machine Learning Engineer",
     "Skills_Required": "Python TensorFlow PyTorch Scikit-Learn NLP Deep Learning Math"},
    {"Job_Title": "Cloud Architect", "Skills_Required": "AWS Azure GCP Docker Kubernetes Linux Security Networking"},
    {"Job_Title": "Cybersecurity Analyst",
     "Skills_Required": "Network Security Ethical Hacking Penetration Testing Firewalls Linux Cryptography"},
    {"Job_Title": "Product Manager",
     "Skills_Required": "Agile Scrum Jira Product Roadmap User Research Wireframing Leadership"},
    {"Job_Title": "UI/UX Designer", "Skills_Required": "Figma Adobe XD Wireframing Prototyping User Research CSS"},

    # --- RARE & EMERGING (FUTURISTIC) JOBS ---
    {"Job_Title": "Prompt Engineer",
     "Skills_Required": "Large Language Models Generative AI OpenAI API NLP Creative Writing Python"},
    {"Job_Title": "Quantum Computing Researcher",
     "Skills_Required": "Quantum Mechanics Linear Algebra Qiskit Python Physics Algorithm Design"},
    {"Job_Title": "Bioinformatics Scientist",
     "Skills_Required": "Biology Python R Genomics Data Mining Computational Biology"},
    {"Job_Title": "AgriTech Data Specialist",
     "Skills_Required": "IoT Data Analysis Drone Mapping Python Agriculture Supply Chain"},
    {"Job_Title": "Blockchain Developer",
     "Skills_Required": "Solidity Smart Contracts Web3.js Cryptography Ethereum Rust"}
]  # Note: You can add 100+ more rows here manually or merge with a Kaggle dataset!

df = pd.DataFrame(jobs_data)
df.to_csv("jobs_dataset.csv", index=False)
print("✅ jobs_dataset.csv created successfully!")