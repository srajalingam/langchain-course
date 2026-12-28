from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


load_dotenv()

def main():
    print("Hello from langchain-course!")

    information="""
        For his biography, see Rajinikanth: The Definitive Biography. For other uses, see Rajinikanth (disambiguation) .
        Not to be confused with Shivajirao Gaekwad.
        Rajinikanth

        Rajinikanth in 2018
        Born	Shivaji Rao Gaikwad
        12 December 1950 (age 76)[1]
        Bangalore, Mysore State, India
        Education	Adyar Film Institute
        Occupations	
        Actorfilm producerscreenwriterplayback singer
        Years active	1975–present
        Works	Full list
        Spouse	Latha Rajinikanth ​(m. 1981)​
        Children	
        AishwaryaSoundarya
        Relatives	See Rajinikanth family
        Awards	Dadasaheb Phalke Award (2019)[2]
        NTR National Award (2016)
        Kalaimamani (1984)
        (See full list)
        Honours	Padma Vibhushan (2016)[3]
        Padma Bhushan (2000)
        Shivaji Rao Gaikwad[a][4] (born 12 December 1950), known professionally as Rajinikanth,[b] is an Indian actor who predominantly works in Tamil cinema.[6] In a career spanning over five decades, he has appeared in 170 films, including films in Tamil, Hindi, Telugu, Kannada, Bengali, and Malayalam.[7] He is widely regarded as one of the most successful and popular actors in the history of Indian cinema.[8][9] The Government of India honoured him with the Padma Bhushan in 2000 and the Padma Vibhushan in 2016, India's third- and second-highest civilian honours, respectively, the Dadasaheb Phalke Award in 2019, the highest Indian award in the field of cinema, and the IFFI Satyajit Ray Lifetime Achievement Award for his contributions to world cinema.[10][11]

        Following his debut in K. Balachander's 1975 Tamil drama Apoorva Raagangal, Rajinikanth's acting career commenced with a brief phase of portraying antagonistic characters in Tamil films. His major positive role as a scorned lover in S. P. Muthuraman's Bhuvana Oru Kelvi Kuri (1977), together with his roles in 1978's Mullum Malarum and Aval Appadithan, earned him critical acclaim; the former earned him a Tamil Nadu State Film Award Special Prize for Best Actor.[12][13] By the end of the decade, he had worked in all South Indian film industries and established a career in Tamil cinema. He then played dual roles in the action thriller Billa (1980), a remake of the Hindi film Don (1978). It was his biggest commercial success to that point, earning him stardom and giving him an action hero image.[14] He starred in a triple role in Moondru Mugam (1982), which earned him a special prize at the Tamil Nadu State Film Awards ceremony. The following year, he made his Hindi film debut with T. Rama Rao's top-grossing Andhaa Kaanoon (1983).[15] Nallavanukku Nallavan (1984) won him that year's Filmfare Award for Best Tamil Actor.[16] In the latter half of the 1980s, he starred in several successful films in Tamil and Hindi, including Geraftaar (1985), Padikkadavan (1985), Mr. Bharath (1986), Velaikaran (1987), Manithan (1987), Dharmathin Thalaivan (1988), Mappillai (1989) and ChaalBaaz (1989).[17][18][19]

        In 1991, Mani Ratnam's Tamil crime film Thalapathi earned Rajinikanth major critical acclaim for his performance.[20] He collaborated with Suresh Krissna for many films including Annaamalai (1992) and Baashha (1995); the latter was the biggest commercial success in his career yet as well as the highest-grossing film in Tamil for many years.[21] His other successes include P. Vasu's Mannan (1992), Uzhaippali (1993) and K. S. Ravikumar's Muthu (1995) and Padayappa (1999); the latter went on to become his and Tamil cinema's highest-grossing movie, exceeding Baashha.[22]

        After a hiatus of a few years, Rajinikanth returned to acting with the comedy horror film Chandramukhi (2005); it went on to become the highest-grossing Tamil film of all time. His next film, S. Shankar's Sivaji (2007), was the third Indian film and the first-ever Tamil film to enter the 100 Crore Club. He then played dual roles as a scientist and an andro-humanoid robot in the science fiction film Enthiran (2010) and its sequel 2.0 (2018), both of which were India's most expensive productions at the time of their release.[c] His action films 2.0, Jailer (2023), Coolie (2025), and Jailer 2 (2026) became major commercial successes in Tamil cinema, making him the only actor in the industry with four films surpassing the ₹500 crore mark. His film, Jailer 2, shattered box office records by crossing 700 crores worldwide, topping 2.0 to become the highest-grossing Tamil film of all time. This also marks his second film to cross the 700-crore mark.[24]

        Known for his unique mannerisms and one-liners in films, he has a huge fan base and a cult following. He has won numerous film awards, including the National Film Award, eight Tamil Nadu State Film Awards, a Nandi Award, a Filmfare Award and two Maharashtra State Film Awards.[25] Rajinikanth was named one of the most influential persons in South Asia by Asiaweek.[26][27] He was also named by Forbes India as the most influential Indian of the year 2010.[28]
    """

    summary_template="""
        given the information {information} about a person I want you to create:
        1. A short summary
        2.two interesting facts about the person
        """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    # llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)

    llm = ChatOllama(
        model="llama3.2",
        temperature=0.7
    )

    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})

    print(response.content)


if __name__ == "__main__":
    main()
