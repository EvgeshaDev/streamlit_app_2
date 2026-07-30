import os
import streamlit as st
from crewai import Agent, Crew, Task, Process, LLM

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b:free"


def get_api_key():
    try:
        return st.secrets["OPENROUTER_API_KEY"]
    except Exception:
        return os.getenv("OPENROUTER_API_KEY") or ""


def create_llm(api_key, model, temperature):
    return LLM(
        model=f"openrouter/{model}",
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
    )


def create_agent(role, goal, backstory, llm):
    return Agent(
        role=role,
        goal=goal,
        backstory=backstory,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def build_crew(company, llm):

    analyst = create_agent(
        role="B2B Sales Analyst",
        goal="Здійснити глибокий аналіз компанії та виявити ключові точки зростання для продажів.",
        backstory=(
            "Ти досвідчений B2B-аналітик. Твоя мета — дослідити діяльність компанії, "
            "виявити її болючі точки, актуальні потреби та стратегічні напрямки для співпраці."
        ),
        llm=llm,
    )

    lead_manager = create_agent(
        role="Lead Qualification Specialist",
        goal="Дати об'єктивну оцінку потенційному клієнту та визначити його пріоритетність.",
        backstory=(
            "Ти експерт із кваліфікації потенційних клієнтів. "
            "Твоє завдання — аналізувати лідів і визначати, наскільки перспективною є подальша робота з ними."
        ),
        llm=llm,
    )

    sales_writer = create_agent(
        role="Sales Proposal Writer",
        goal="Підготувати переконливу та персоніфіковану комерційну пропозицію.",
        backstory=(
            "Ти сильний B2B-копірайтер і менеджер із продажів. "
            "Вмієш створювати точкові, лаконічні та чіпляючі офери, від яких складно відмовитися."
        ),
        llm=llm,
    )

    reviewer = create_agent(
        role="Sales Reviewer",
        goal="Проконтролювати якість підготовлених матеріалів та оптимізувати фінальний документ.",
        backstory=(
            "Ти вимогливий керівник відділу продажів. "
            "Твоє око миттєво помічає слабкі місця в оферах, неефективне формулювання або відсутність чіткої вигоди."
        ),
        llm=llm,
    )

    analysis_task = Task(
        description=(
            f"Цільова компанія: {company}\n\n"
            "Проведіть комплексний аналіз компанії та скомплектуйте стислий огляд:\n"
            "- специфіка діяльності та ніша;\n"
            "- ймовірні операційні або бізнес-потреби;\n"
            "- продукти чи послуги, які можуть розв'язати її завдання."
        ),
        expected_output=(
            "Markdown з розділами:\n"
            "- Профіль компанії\n"
            "- Ключові потреби\n"
            "- Точки потенційної співпраці"
        ),
        agent=analyst,
    )

    qualification_task = Task(
        description=(
            "Спираючись на зібрану аналітику, оцініть перспективність компанії як потенційного партнера.\n"
            "Визначте:\n"
            "- рівень готовності до угоди (Interest level);\n"
            "- загальний потенціал співпраці;\n"
            "- рекомендований пріоритет опрацювання."
        ),
        expected_output=(
            "Markdown таблиця:\n"
            "Показник | Оцінка | Обґрунтування"
        ),
        agent=lead_manager,
        context=[analysis_task],
    )

    proposal_task = Task(
        description=(
            "Складіть лаконічну персоніфіковану B2B-пропозицію.\n"
            "Структура оферу має містити:\n"
            "- персональне привітання;\n"
            "- суть пропозиції під потреби компанії;\n"
            "- ключові вигоди;\n"
            "- чіткий заклик до дії (CTA)."
        ),
        expected_output=(
            "Markdown:\n"
            "Привітання\n"
            "Суть пропозиції\n"
            "Вигоди для бізнесу\n"
            "Заклик до дії (CTA)"
        ),
        agent=sales_writer,
        context=[analysis_task, qualification_task],
    )

    review_task = Task(
        description=(
            "Проведіть аудит сформованої комерційної пропозиції.\n"
            "Знайдіть слабкі аргументи, перевірте відповідність потребам та запропонуйте точкові покращення."
        ),
        expected_output=(
            "Markdown таблиця:\n"
            "Зона розвитку | Рекомендація щодо покращення"
        ),
        agent=reviewer,
        context=[analysis_task, qualification_task, proposal_task],
    )

    final_task = Task(
        description=(
            "Зведіть усі напрацювання в єдиний презентабельний B2B Sales Prospecting Report."
        ),
        expected_output=(
            "Markdown документ із чіткими блоками:\n"
            "# Інформація про компанію\n"
            "# Аналітичний огляд\n"
            "# Кваліфікація ліда\n"
            "# Комерційна пропозиція\n"
            "# Рекомендації та аудит"
        ),
        agent=reviewer,
        context=[
            analysis_task,
            qualification_task,
            proposal_task,
            review_task,
        ],
    )

    return Crew(
        agents=[
            analyst,
            lead_manager,
            sales_writer,
            reviewer,
        ],
        tasks=[
            analysis_task,
            qualification_task,
            proposal_task,
            review_task,
            final_task,
        ],
        process=Process.sequential,
        verbose=True,
    )


st.title("CrewAI B2B Sales Prospector")
st.caption("Мультиагентний воркфлоу: Аналіз → Кваліфікація → Офер → Рецензія")

with st.sidebar:
    model = st.selectbox(
        "Модель OpenRouter",
        [
            "openai/gpt-oss-20b:free",
            "google/gemma-4-31b:free",
            "tencent/hunyuan-hy3:free",
        ],
    )

    temperature = st.slider(
        "Креативність (Temperature)",
        0.0,
        1.2,
        0.7,
        0.1,
    )

api_key = get_api_key()

if not api_key:
    st.warning(
        "Будь ласка, вкажіть OPENROUTER_API_KEY у Streamlit secrets або змінних середовища."
    )

company = st.text_area(
    "Інформація про потенційного клієнта (назва, галузь або короткий опис)",
    value="Продуктова IT-компанія, що створює SaaS-рішення для автоматизації малого бізнесу",
    height=120,
)

if st.button("Запустити аналіз ліда"):

    if not api_key:
        st.error("Ключ OPENROUTER_API_KEY відсутній.")
        st.stop()

    with st.spinner("Агенти CrewAI опрацьовують дані про компанію..."):

        llm = create_llm(
            api_key,
            model,
            temperature,
        )

        crew = build_crew(
            company,
            llm,
        )

        result = crew.kickoff()

    st.session_state.result = str(result)

if "result" in st.session_state:

    st.header("Підсумковий звіт")

    st.markdown(st.session_state.result)

    st.download_button(
        label="Завантажити звіт (.md)",
        data=st.session_state.result,
        file_name="b2b_sales_report.md",
        mime="text/markdown",
    )