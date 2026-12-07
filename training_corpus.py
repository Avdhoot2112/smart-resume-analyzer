"""
training_corpus.py - Curated labeled resume training dataset and adversarial
boundary test cases for offline NLP model training and optimization.
"""

from typing import Any, Dict, List

# Each sample contains:
# - text: realistic resume excerpt/full text with varied phrasings & aliases
# - role: ground-truth target role
# - quality_tier: 'strong', 'moderate', or 'weak'
# - target_score: calibrated reference quality score (0-100)
TRAINING_RESUMES: List[Dict[str, Any]] = [
    # ==================== DATA ANALYST ====================
    {
        "role": "Data Analyst",
        "quality_tier": "strong",
        "target_score": 94.0,
        "text": (
            "Priya Nair\npriya.nair@email.com | +91 9845012345 | linkedin.com/in/priyanair | github.com/priyanair\n"
            "EDUCATION\nB.Tech in Computer Science, NIT Surathkal, CGPA 8.9/10\n"
            "TECHNICAL SKILLS\nSQL, PostgreSQL, Python, R, Tableau, Power BI, DAX, Excel, Pivot Tables, Pandas, NumPy, Statistics, Data Visualization, ETL, BigQuery, Snowflake, Looker, KPI, A/B Testing\n"
            "EXPERIENCE\nData Analyst at RetailMetrics Corp\n"
            "- Engineered automated SQL and ETL data pipelines in BigQuery, reducing weekly reporting turnaround by 45%.\n"
            "- Built executive Power BI and Tableau dashboards tracking 18 core KPI metrics across 120+ retail stores.\n"
            "- Conducted A/B testing and statistical hypothesis testing, driving a 14% uplift in checkout conversion.\n"
            "PROJECTS\nCustomer Churn & Cohort Analytics: Analyzed 250,000+ transactions using Python, Pandas, and Matplotlib.\n"
            "CERTIFICATIONS\nGoogle Data Analytics Professional Certificate, Microsoft Power BI Data Analyst"
        ),
    },
    {
        "role": "Data Analyst",
        "quality_tier": "strong",
        "target_score": 90.0,
        "text": (
            "Rohan Kulkarni\nrohan.k@analytics.in | 9823456789 | linkedin.com/in/rohank\n"
            "EDUCATION\nM.Sc in Statistics, University of Pune (8.6 CGPA)\n"
            "SKILLS\nMySQL, T-SQL, Python, Pandas, NumPy, Seaborn, Matplotlib, PowerBI, Excel, VLOOKUP, Data Cleaning, Data Modeling, Data Warehousing, Snowflake, Looker Studio\n"
            "WORK EXPERIENCE\nBusiness Intelligence Analyst Intern\n"
            "- Automated data wrangling and cleaning workflows using Python and Pandas, saving 12 hours per week.\n"
            "- Designed dimensional data modeling schemas and Snowflake data marts supporting 40+ business stakeholders.\n"
            "- Delivered interactive KPI dashboards and funnel analytics reports increasing retention by 19%.\n"
            "PROJECTS\nSupply Chain Demand Forecasting Dashboard built with SQL, Excel, and Power BI.\n"
            "CERTIFICATIONS\nTableau Desktop Specialist, Coursera Excel Skills for Business"
        ),
    },
    {
        "role": "Data Analyst",
        "quality_tier": "strong",
        "target_score": 88.0,
        "text": (
            "Meera Krishnan\nmeera.krishnan@mail.com | +91 9900112233 | github.com/meeradata\n"
            "EDUCATION\nB.Sc Mathematics & Computing, Delhi University, 87%\n"
            "SKILLS\nSQL, Python, R programming, Tableau, Excel, Statistics, Hypothesis Testing, Data Visualization, ETL, Business Intelligence, Dashboard, A/B Testing, Redshift\n"
            "EXPERIENCE\nProduct Data Analyst\n"
            "- Analyzed user funnel drop-offs across 500k monthly sessions using SQL and R.\n"
            "- Spearheaded experimentation and split testing frameworks reducing acquisition cost by 22%.\n"
            "- Standardized KPI definitions and executive reporting decks across 5 product squads.\n"
            "PROJECTS\nE-Commerce Revenue Attribution Model using Python, SQL, and Tableau.\n"
            "CERTIFICATIONS\nIBM Data Analyst Professional Certificate"
        ),
    },
    {
        "role": "Data Analyst",
        "quality_tier": "moderate",
        "target_score": 68.0,
        "text": (
            "Karan Verma\nkaran.verma@gmail.com | 9871234560\n"
            "EDUCATION\nBBA in Business Analytics, Christ University\n"
            "SKILLS\nSQL, Excel, Tableau, Power BI, Python, Data Cleaning, Dashboard\n"
            "EXPERIENCE\nJunior Analyst Intern\n"
            "- Prepared weekly Excel spreadsheets and Power BI sales dashboards for regional managers.\n"
            "- Cleaned survey datasets and generated summary statistics.\n"
            "PROJECTS\nSales Performance Tracker in Tableau and SQL."
        ),
    },
    {
        "role": "Data Analyst",
        "quality_tier": "moderate",
        "target_score": 64.0,
        "text": (
            "Sneha Joshi\nsneha.j@domain.com | +91 9765432109\n"
            "EDUCATION\nB.Com Honors, Mumbai University, 79%\n"
            "SKILLS\nMicrosoft Excel, Pivot Tables, VLOOKUP, SQL, MySQL, Reporting, KPI, Business Intelligence\n"
            "EXPERIENCE\nOperations Analyst\n"
            "- Tracked daily operational KPIs and reconciled 3,000+ invoice records in SQL and Excel.\n"
            "PROJECTS\nFinancial Variance Dashboard using Excel and Power Query."
        ),
    },
    {
        "role": "Data Analyst",
        "quality_tier": "weak",
        "target_score": 38.0,
        "text": (
            "Deepak Sharma\ndeepak@mail.com\n"
            "EDUCATION\nGraduate in Commerce\n"
            "SKILLS\nExcel, SQL, Charts, Data Entry\n"
            "EXPERIENCE\nWorked on spreadsheets and monthly reports for office team."
        ),
    },
    {
        "role": "Data Analyst",
        "quality_tier": "strong",
        "target_score": 87.0,
        "text": (
            "Anjali Deshmukh\nanjali.d@techmail.com | +91 9123456780 | linkedin.com/in/anjalid\n"
            "EDUCATION\nB.E. Information Technology, COEP Pune, CGPA 8.4\n"
            "SKILLS\nPython, SQL, BigQuery, dbt, Looker, Tableau, Pandas, NumPy, Matplotlib, Statistics, ETL, Data Modeling, Data Visualization, A/B Testing\n"
            "EXPERIENCE\nAnalytics Engineer Intern\n"
            "- Transformed raw event streams with dbt and BigQuery SQL, cutting dashboard query latency by 55%.\n"
            "- Built Looker self-service analytics explores used by 60+ team members daily.\n"
            "PROJECTS\nSaaS Subscription Retention Analysis using Python, Pandas, and Statistics.\n"
            "CERTIFICATIONS\nGoogle Cloud Data Analytics Certificate"
        ),
    },
    {
        "role": "Data Analyst",
        "quality_tier": "moderate",
        "target_score": 70.0,
        "text": (
            "Nikhil Rao\nnikhil.rao@example.com | 9988776655 | github.com/nikhilrao\n"
            "EDUCATION\nB.Tech Electronics, VIT Vellore (8.1 CGPA)\n"
            "SKILLS\nPython, Pandas, SQL, PostgreSQL, Power BI, Excel, Statistics, Data Visualization\n"
            "EXPERIENCE\nData Intern\n"
            "- Analyzed marketing campaign ROI across 10,000+ leads and built Power BI reports.\n"
            "PROJECTS\nIPL Cricket Analytics Dashboard using Python, Matplotlib, and SQL."
        ),
    },

    # ==================== WEB DEVELOPER ====================
    {
        "role": "Web Developer",
        "quality_tier": "strong",
        "target_score": 95.0,
        "text": (
            "Aarav Mehta\naarav.mehta@example.com | +91 9876543210 | linkedin.com/in/aarav-mehta | github.com/aarav-mehta\n"
            "EDUCATION\nB.Tech Computer Science, IIT Bombay, CGPA 8.85\n"
            "TECHNICAL SKILLS\nHTML5, CSS3, JavaScript, TypeScript, React, Next.js, Node.js, Express, Python, Flask, Django, REST API, GraphQL, Git, Tailwind CSS, PostgreSQL, SQL, MongoDB, Docker, CI/CD, Microservices, Responsive Design, Jest, JWT\n"
            "EXPERIENCE\nFull Stack Developer at Nexus Tech\n"
            "- Engineered high-throughput REST APIs using Flask and PostgreSQL serving 15,000+ daily active users.\n"
            "- Optimized database queries reducing API latency by 38% and improved frontend Lighthouse scores to 96.\n"
            "- Built responsive UI components with React, TypeScript, Next.js, and Tailwind CSS, lifting conversion by 22%.\n"
            "- Implemented automated CI/CD pipelines with Docker and GitHub Actions.\n"
            "PROJECTS\nE-Commerce Microservices Platform built with React, Express, MongoDB, and Docker.\n"
            "CERTIFICATIONS\nMeta Frontend Developer Specialization, AWS Solutions Architect"
        ),
    },
    {
        "role": "Web Developer",
        "quality_tier": "strong",
        "target_score": 91.0,
        "text": (
            "Ishita Banerjee\nishita.b@webdev.io | +91 9830011223 | linkedin.com/in/ishitab | github.com/ishitab\n"
            "EDUCATION\nB.E. Computer Engineering, Jadavpur University, 9.0 CGPA\n"
            "SKILLS\nJavaScript, TypeScript, ReactJS, Redux, Next.js, HTML, CSS, Tailwind CSS, NodeJS, Express, MongoDB, SQL, GraphQL, REST API, Git, Unit Testing, Agile, Docker\n"
            "WORK EXPERIENCE\nFrontend Engineer Intern\n"
            "- Architected modular React and TypeScript design system adopted across 4 web applications.\n"
            "- Reduced bundle size by 42% through code-splitting and optimized asset caching.\n"
            "- Collaborated in Agile sprints and wrote Jest unit tests reaching 90% coverage.\n"
            "PROJECTS\nReal-Time Collaborative Kanban Board using Next.js, Node.js, WebSockets, and MongoDB.\n"
            "CERTIFICATIONS\nFull Stack Open Certificate (University of Helsinki)"
        ),
    },
    {
        "role": "Web Developer",
        "quality_tier": "strong",
        "target_score": 89.0,
        "text": (
            "Siddharth Nair\nsid.nair@devmail.com | 9811223344 | github.com/sidnair | linkedin.com/in/sidnair\n"
            "EDUCATION\nMCA, NIT Trichy, CGPA 8.7\n"
            "SKILLS\nPython, Django, Flask, FastAPI, JavaScript, React, HTML, CSS, Bootstrap, PostgreSQL, Redis, Docker, REST API, JWT, OAuth, Git, CI/CD, Microservices\n"
            "EXPERIENCE\nBackend Web Developer\n"
            "- Developed secure Django and FastAPI microservices handling 800+ requests per second.\n"
            "- Integrated OAuth2 and JWT authentication with role-based access control.\n"
            "- Automated integration testing and Docker deployments on every pull request.\n"
            "PROJECTS\nMulti-Tenant SaaS Billing Portal built with Django, React, and PostgreSQL.\n"
            "CERTIFICATIONS\nHackerRank Problem Solving & Python Certificate"
        ),
    },
    {
        "role": "Web Developer",
        "quality_tier": "moderate",
        "target_score": 69.0,
        "text": (
            "Tanvi Gupta\ntanvi.g@gmail.com | +91 9876012345\n"
            "EDUCATION\nBCA, Symbiosis Institute, CGPA 7.8\n"
            "SKILLS\nHTML, CSS, JavaScript, React, Node.js, Express, MongoDB, Git, Responsive Design\n"
            "EXPERIENCE\nWeb Development Intern\n"
            "- Built landing pages and responsive forms using HTML, CSS, and React.\n"
            "- Created CRUD REST API endpoints in Express and MongoDB.\n"
            "PROJECTS\nPersonal Blog App with React and Node.js."
        ),
    },
    {
        "role": "Web Developer",
        "quality_tier": "moderate",
        "target_score": 65.0,
        "text": (
            "Arjun Malhotra\narjun.m@outlook.com | 9711223344 | github.com/arjunm\n"
            "EDUCATION\nB.Tech CSE, Manipal University\n"
            "SKILLS\nPython, Flask, HTML, CSS, Tailwind CSS, SQLite, JavaScript, Git\n"
            "EXPERIENCE\nFreelance Web Developer\n"
            "- Designed and deployed 3 responsive business websites using Flask and Tailwind CSS.\n"
            "PROJECTS\nEvent Booking Web App using Flask, SQL, and JavaScript."
        ),
    },
    {
        "role": "Web Developer",
        "quality_tier": "weak",
        "target_score": 36.0,
        "text": (
            "Vikash Kumar\n"
            "SKILLS\nHTML, CSS, Basic JavaScript\n"
            "EXPERIENCE\nMade a college website using HTML pages.\n"
            "EDUCATION\nB.Sc IT student."
        ),
    },
    {
        "role": "Web Developer",
        "quality_tier": "strong",
        "target_score": 88.0,
        "text": (
            "Neha Kapoor\nneha.kapoor@tech.in | +91 9899001122 | linkedin.com/in/nehakapoor | github.com/nehak\n"
            "EDUCATION\nB.Tech IT, IIIT Hyderabad, 8.9 CGPA\n"
            "SKILLS\nTypeScript, React, Angular, Node.js, Express, GraphQL, HTML, CSS, Sass, Tailwind CSS, PostgreSQL, Docker, CI/CD, Playwright, Unit Testing, Agile\n"
            "EXPERIENCE\nSoftware Engineer - Web\n"
            "- Delivered GraphQL APIs and responsive React dashboards supporting 25,000+ monthly active users.\n"
            "- Automated end-to-end testing with Playwright, reducing production regressions by 60%.\n"
            "PROJECTS\nReal-Time Analytics Portal using TypeScript, React, GraphQL, and PostgreSQL.\n"
            "CERTIFICATIONS\nMeta Backend Developer Certificate"
        ),
    },
    {
        "role": "Web Developer",
        "quality_tier": "moderate",
        "target_score": 71.0,
        "text": (
            "Devansh Shah\ndevansh@web.dev | 9825012345 | github.com/devansh\n"
            "EDUCATION\nB.E. Computer Science, Gujarat Technological University (8.0 CGPA)\n"
            "SKILLS\nJavaScript, React, Vue.js, Node.js, Express, MongoDB, HTML, CSS, REST API, Git\n"
            "EXPERIENCE\nJunior Full Stack Developer\n"
            "- Implemented REST API integrations and responsive UI layouts using Vue and Node.js.\n"
            "PROJECTS\nTask Manager Web Application with React, Express, and MongoDB."
        ),
    },

    # ==================== AI ENGINEER ====================
    {
        "role": "AI Engineer",
        "quality_tier": "strong",
        "target_score": 95.0,
        "text": (
            "Aditya Iyer\naditya.iyer@ailabs.in | +91 9840098765 | linkedin.com/in/adityaiyer | github.com/adityaiyer\n"
            "EDUCATION\nM.Tech in Artificial Intelligence, IISc Bangalore, CGPA 9.2\n"
            "TECHNICAL SKILLS\nPython, Machine Learning, Deep Learning, NLP, spaCy, NLTK, PyTorch, TensorFlow, Scikit-Learn, Computer Vision, OpenCV, Data Preprocessing, Model Evaluation, Feature Engineering, Pandas, NumPy, LLM, RAG, LangChain, Transformers, Hugging Face, FastAPI, MLOps, XGBoost\n"
            "EXPERIENCE\nAI/ML Engineer at NeuralScale\n"
            "- Architected production RAG pipelines using LangChain, Hugging Face embeddings, and FastAPI, serving 50,000+ queries daily.\n"
            "- Fine-tuned transformer NLP models in PyTorch, improving named entity recognition F1 score by 18%.\n"
            "- Built automated MLOps training and model evaluation pipelines using MLflow and Docker.\n"
            "PROJECTS\nMedical Document Semantic Search & QA System built with LLM, RAG, PyTorch, and FastAPI.\n"
            "CERTIFICATIONS\nDeepLearning.AI Generative AI Specialization, Stanford Machine Learning"
        ),
    },
    {
        "role": "AI Engineer",
        "quality_tier": "strong",
        "target_score": 90.0,
        "text": (
            "Kavya Menon\nkavya.menon@ml.org | +91 9911223344 | linkedin.com/in/kavyamenon | github.com/kavyaml\n"
            "EDUCATION\nB.Tech Computer Science (AI Track), IIT Madras, CGPA 8.9\n"
            "SKILLS\nPython, PyTorch, TensorFlow, Keras, Scikit-Learn, XGBoost, Computer Vision, OpenCV, YOLO, Deep Learning, Machine Learning, Data Preprocessing, Feature Engineering, Model Evaluation, Pandas, NumPy, FastAPI, MLOps\n"
            "WORK EXPERIENCE\nMachine Learning Engineer Intern\n"
            "- Engineered real-time object detection models with PyTorch and OpenCV achieving 94% mAP at 45 FPS.\n"
            "- Automated feature engineering and hyperparameter tuning pipelines reducing training time by 35%.\n"
            "- Deployed inference microservices using FastAPI and Docker.\n"
            "PROJECTS\nAutomated Defect Inspection System using Computer Vision, YOLO, and TensorFlow.\n"
            "CERTIFICATIONS\nTensorFlow Developer Certificate, NVIDIA Deep Learning Institute"
        ),
    },
    {
        "role": "AI Engineer",
        "quality_tier": "strong",
        "target_score": 88.0,
        "text": (
            "Shruti Sharma\nshruti.ai@example.com | 9810981098 | github.com/shrutiai\n"
            "EDUCATION\nB.E. Data Science & AI, RVCE Bangalore, 8.7 CGPA\n"
            "SKILLS\nPython, NLP, spaCy, NLTK, Transformers, BERT, Hugging Face, LangChain, LLM, RAG, Vector Database, Scikit-Learn, Pandas, NumPy, Machine Learning, Deep Learning, Model Evaluation, FastAPI\n"
            "EXPERIENCE\nNLP Engineer Intern\n"
            "- Built resume classification and semantic matching models using spaCy, NLTK, and Scikit-Learn.\n"
            "- Implemented retrieval-augmented generation workflows with FAISS vector search and LangChain.\n"
            "- Evaluated model precision and recall across 10,000+ labeled documents.\n"
            "PROJECTS\nMultilingual Support Ticket Triage Engine with Hugging Face Transformers and FastAPI.\n"
            "CERTIFICATIONS\nCoursera Natural Language Processing Specialization"
        ),
    },
    {
        "role": "AI Engineer",
        "quality_tier": "moderate",
        "target_score": 69.0,
        "text": (
            "Harshvardhan Patel\nharsh.ml@gmail.com | +91 9825112233\n"
            "EDUCATION\nB.Tech Computer Science, Nirma University, CGPA 8.0\n"
            "SKILLS\nPython, Machine Learning, Scikit-Learn, Pandas, NumPy, TensorFlow, Data Preprocessing, NLP\n"
            "EXPERIENCE\nML Research Intern\n"
            "- Preprocessed tabular datasets and trained classification models with Scikit-Learn and XGBoost.\n"
            "- Evaluated accuracy and F1 metrics across validation splits.\n"
            "PROJECTS\nSentiment Analysis Web App using NLTK and Flask."
        ),
    },
    {
        "role": "AI Engineer",
        "quality_tier": "moderate",
        "target_score": 66.0,
        "text": (
            "Riya Chatterjee\nriya.c@mail.com | 9831234567 | github.com/riyac\n"
            "EDUCATION\nB.Tech Electronics, NIT Durgapur (7.9 CGPA)\n"
            "SKILLS\nPython, Deep Learning, PyTorch, Computer Vision, OpenCV, Pandas, NumPy, Model Evaluation\n"
            "EXPERIENCE\nAI Project Trainee\n"
            "- Trained CNN image classifiers in PyTorch achieving 89% validation accuracy.\n"
            "PROJECTS\nTraffic Sign Recognition using OpenCV and TensorFlow."
        ),
    },
    {
        "role": "AI Engineer",
        "quality_tier": "weak",
        "target_score": 35.0,
        "text": (
            "Aman Verma\n"
            "SKILLS\nPython, AI, ChatGPT\n"
            "EXPERIENCE\nInterested in machine learning and artificial intelligence.\n"
            "EDUCATION\nEngineering student."
        ),
    },
    {
        "role": "AI Engineer",
        "quality_tier": "strong",
        "target_score": 89.0,
        "text": (
            "Pranav Joshi\npranav.joshi@ai.dev | +91 9820112233 | linkedin.com/in/pranavj | github.com/pranavj\n"
            "EDUCATION\nM.S. Data Science, IIIT Bangalore, 3.8 GPA\n"
            "SKILLS\nPython, Machine Learning, Deep Learning, PyTorch, Scikit-Learn, XGBoost, LightGBM, Feature Engineering, Model Evaluation, Data Preprocessing, LLM, LangChain, RAG, MLOps, MLflow, FastAPI\n"
            "EXPERIENCE\nApplied Scientist\n"
            "- Engineered gradient boosting and neural ranking models improving click-through rate by 21%.\n"
            "- Orchestrated MLflow experiment tracking and automated model evaluation gates.\n"
            "PROJECTS\nEnterprise Knowledge Copilot using RAG, LangChain, and Hugging Face.\n"
            "CERTIFICATIONS\nAWS Certified Machine Learning Specialty"
        ),
    },
    {
        "role": "AI Engineer",
        "quality_tier": "moderate",
        "target_score": 67.0,
        "text": (
            "Tanya Roy\ntanya.roy@example.com | 9874561230\n"
            "EDUCATION\nB.Tech CSE, SRM University, CGPA 8.3\n"
            "SKILLS\nPython, Machine Learning, NLP, spaCy, Scikit-Learn, Pandas, NumPy, TensorFlow\n"
            "EXPERIENCE\nData Science Intern\n"
            "- Built text extraction and keyword clustering scripts using spaCy and Scikit-Learn.\n"
            "PROJECTS\nResume Keyword Matcher using NLP, NLTK, and Python."
        ),
    },

    # ==================== CLOUD ENGINEER ====================
    {
        "role": "Cloud Engineer",
        "quality_tier": "strong",
        "target_score": 95.0,
        "text": (
            "Vikramaditya Rao\nvikram.rao@cloudops.in | +91 9880012345 | linkedin.com/in/vikramcloud | github.com/vikramcloud\n"
            "EDUCATION\nB.Tech Information Technology, NIT Warangal, CGPA 8.6\n"
            "TECHNICAL SKILLS\nAWS, Azure, GCP, Docker, Kubernetes, Terraform, IaC, CI/CD, Linux, Networking, Cloud Security, Serverless, Python, Bash, Monitoring, Ansible, Jenkins, GitHub Actions, Prometheus, Grafana, Helm, Load Balancing, IAM, Git\n"
            "EXPERIENCE\nCloud & DevOps Engineer at SkyScale Systems\n"
            "- Provisioned multi-region AWS VPC, EKS Kubernetes clusters, and IAM policies using Terraform IaC, cutting setup time by 70%.\n"
            "- Automated CI/CD pipelines with GitHub Actions, Jenkins, and Helm charts across 30+ microservices.\n"
            "- Implemented Prometheus and Grafana monitoring with alert thresholds, reducing mean time to recovery by 45%.\n"
            "- Hardened cloud security with least-privilege IAM, Vault secrets management, and automated compliance checks.\n"
            "PROJECTS\nZero-Downtime Kubernetes Deployment Platform on AWS EKS using Terraform and ArgoCD.\n"
            "CERTIFICATIONS\nAWS Certified Solutions Architect, Certified Kubernetes Administrator (CKA)"
        ),
    },
    {
        "role": "Cloud Engineer",
        "quality_tier": "strong",
        "target_score": 91.0,
        "text": (
            "Saurabh Tiwari\nsaurabh.t@devops.io | +91 9818012345 | linkedin.com/in/saurabht | github.com/saurabht\n"
            "EDUCATION\nB.E. Computer Science, BITS Pilani, 8.5 CGPA\n"
            "SKILLS\nGCP, AWS, Docker, Kubernetes, k8s, Terraform, Ansible, Linux, Bash, Shell Scripting, Python, CI/CD, GitLab CI, Monitoring, Prometheus, Grafana, Load Balancing, Cloud Security, Networking\n"
            "WORK EXPERIENCE\nSite Reliability Engineer\n"
            "- Managed production GKE Kubernetes clusters serving 99.98% uptime across 200+ pods.\n"
            "- Built Ansible playbooks and Terraform modules automating Linux server provisioning across 80 nodes.\n"
            "- Configured Nginx load balancing, SSL/TLS termination, and Datadog observability dashboards.\n"
            "PROJECTS\nServerless Event Pipeline on AWS Lambda and Terraform with automated CloudWatch alerting.\n"
            "CERTIFICATIONS\nGoogle Cloud Professional Cloud Architect, HashiCorp Terraform Associate"
        ),
    },
    {
        "role": "Cloud Engineer",
        "quality_tier": "strong",
        "target_score": 88.0,
        "text": (
            "Nandini Reddy\nnandini.r@azurecloud.com | 9900990011 | linkedin.com/in/nandinicloud\n"
            "EDUCATION\nB.Tech CSE, IIIT Bangalore, CGPA 8.4\n"
            "SKILLS\nAzure, AWS, Docker, Kubernetes, Terraform, IaC, CI/CD, Jenkins, GitHub Actions, Python, Bash, Linux, Networking, Cloud Security, IAM, Serverless, Monitoring, Helm\n"
            "EXPERIENCE\nCloud Infrastructure Engineer\n"
            "- Migrated 18 legacy workloads to Azure AKS and serverless containers, reducing monthly cloud spend by 32%.\n"
            "- Enforced DevSecOps scanning in Jenkins CI/CD pipelines and automated IAM role audits.\n"
            "PROJECTS\nMulti-Cloud Disaster Recovery Automation using Terraform, AWS, and Azure.\n"
            "CERTIFICATIONS\nMicrosoft Certified Azure Administrator Associate"
        ),
    },
    {
        "role": "Cloud Engineer",
        "quality_tier": "moderate",
        "target_score": 68.0,
        "text": (
            "Manish Agrawal\nmanish.cloud@gmail.com | +91 9829012345\n"
            "EDUCATION\nB.Tech IT, Jaipur Engineering College, 7.6 CGPA\n"
            "SKILLS\nAWS, EC2, S3, Docker, Linux, Bash, Git, CI/CD, Networking\n"
            "EXPERIENCE\nCloud Support Intern\n"
            "- Configured AWS EC2 instances, S3 buckets, and security groups for staging environments.\n"
            "- Containerized Python web apps with Docker and wrote Bash backup scripts.\n"
            "PROJECTS\nAutomated Docker Web Hosting Pipeline on AWS."
        ),
    },
    {
        "role": "Cloud Engineer",
        "quality_tier": "moderate",
        "target_score": 65.0,
        "text": (
            "Pooja Deshpande\npooja.devops@mail.com | 9860012345 | github.com/poojadevops\n"
            "EDUCATION\nB.E. Electronics, Pune University, 8.0 CGPA\n"
            "SKILLS\nDocker, Kubernetes, Jenkins, GitHub Actions, Linux, Python, Terraform, AWS\n"
            "EXPERIENCE\nDevOps Trainee\n"
            "- Built Jenkins CI/CD jobs to test and push Docker images to container registries.\n"
            "PROJECTS\nKubernetes Microservice Demo with Helm and Prometheus."
        ),
    },
    {
        "role": "Cloud Engineer",
        "quality_tier": "weak",
        "target_score": 37.0,
        "text": (
            "Suresh Yadav\n"
            "SKILLS\nWindows, Linux basics, Networking\n"
            "EXPERIENCE\nManaged computer lab network cables and printers.\n"
            "EDUCATION\nDiploma in IT."
        ),
    },
    {
        "role": "Cloud Engineer",
        "quality_tier": "strong",
        "target_score": 89.0,
        "text": (
            "Raghavendra Bhat\nraghav.bhat@infra.dev | +91 9845566778 | github.com/raghavinfra\n"
            "EDUCATION\nB.Tech ECE, NITK Surathkal, CGPA 8.7\n"
            "SKILLS\nAWS, GCP, Docker, Kubernetes, Terraform, Ansible, Helm, Prometheus, Grafana, CI/CD, GitHub Actions, Linux, Bash, Python, Cloud Security, IAM, Load Balancing, Serverless\n"
            "EXPERIENCE\nPlatform Engineer\n"
            "- Designed Terraform landing zones across 12 AWS accounts with centralized IAM and CloudWatch monitoring.\n"
            "- Reduced deployment rollback incidents by 65% using ArgoCD GitOps and Helm.\n"
            "PROJECTS\nObservability Stack with Prometheus, Grafana, and OpenTelemetry on Kubernetes.\n"
            "CERTIFICATIONS\nAWS DevOps Engineer Professional"
        ),
    },
    {
        "role": "Cloud Engineer",
        "quality_tier": "moderate",
        "target_score": 69.0,
        "text": (
            "Gaurav Saxena\ngaurav.s@mail.com | 9811554433\n"
            "EDUCATION\nMCA, Delhi University, 8.1 CGPA\n"
            "SKILLS\nAWS, Docker, Linux, Bash, Python, Git, Jenkins, Monitoring, Networking\n"
            "EXPERIENCE\nJunior Linux & Cloud Administrator\n"
            "- Monitored server uptime, configured Nginx reverse proxies, and automated log rotation in Bash.\n"
            "PROJECTS\nCI/CD Pipeline for Flask App using Jenkins and Docker."
        ),
    },
]

# Adversarial negative test cases to verify zero false positives during training/eval
ADVERSARIAL_BOUNDARY_CASES: List[Dict[str, Any]] = [
    {
        "text": "The candidate has four years of experience in digital advertising.",
        "forbidden_skills": ["R", "C", "Git", "Go"],
    },
    {
        "text": "Please go to the office c/o the regional manager for vitamin c supplements.",
        "forbidden_skills": ["Go", "C", "R"],
    },
    {
        "text": "Developed 3 years of curriculum and research reports.",
        "forbidden_skills": ["R", "C", "Go"],
    },
    {
        "text": "Built scalable services with C++, C#, .NET, Go, R, and Node.js.",
        "required_skills": ["C++", "C#", ".NET", "Go", "R", "Node.js"],
    },
    {
        "text": "Used ReactJS, NextJS, Postgres, PowerBI, k8s, sklearn, and GenAI.",
        "required_skills": ["React", "Next.js", "SQL", "Power BI", "Kubernetes", "Scikit-Learn", "LLM"],
    },
]
