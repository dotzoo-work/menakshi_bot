import os
import openai
import pinecone
from dotenv import load_dotenv
from agno_config import AGENT_CONFIG

load_dotenv()

class AdvancedRAGChatbot:
    def __init__(self):
        self.client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        pinecone.init(
            api_key=os.getenv('PINECONE_API_KEY'),
            environment=os.getenv('PINECONE_ENVIRONMENT')
        )
        
        self.index_name = "dr-chatbot-index"
        
        if self.index_name not in pinecone.list_indexes():
            pinecone.create_index(
                name=self.index_name,
                dimension=1536,
                metric='cosine'
            )
        self.index = pinecone.Index(self.index_name)
        
        # Agent configuration
        self.agent_config = AGENT_CONFIG

    def search_knowledge_base(self, query: str, top_k: int = 3) -> dict:
        """Search the medical knowledge base for relevant information"""
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        )
        query_embedding = response.data[0].embedding
        
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        return {
            "query": query,
            "relevant_chunks": [match['metadata']['text'] for match in results['matches']],
            "confidence_scores": [match['score'] for match in results['matches']]
        }

    def analyze_context(self, context_chunks: list, user_question: str) -> str:
        """Analyze retrieved context and provide reasoning"""
        context_text = "\n\n".join(context_chunks)
        
        analysis_prompt = f"""
        Analyze the following medical context and provide structured reasoning for the question.
        
        Context: {context_text}
        
        Question: {user_question}
        
        Provide analysis in this format:
        1. Key Medical Concepts Identified:
        2. Evidence from Context:
        3. Clinical Reasoning:
        4. Conclusion:
        """
        
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": analysis_prompt}],
            temperature=0.3
        )
        
        return response.choices[0].message.content

    def load_medical_knowledge(self, file_path: str):
        """Load medical text into knowledge base"""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Chunk text
        chunks = []
        sentences = text.split('. ')
        chunk_size = 3  # 3 sentences per chunk
        
        for i in range(0, len(sentences), chunk_size):
            chunk = '. '.join(sentences[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        # Embed and store
        for i, chunk in enumerate(chunks):
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=chunk
            )
            embedding = response.data[0].embedding
            
            self.index.upsert([(
                f"medical_chunk_{i}",
                embedding,
                {"text": chunk, "chunk_id": i}
            )])
        
        print(f"Loaded {len(chunks)} medical knowledge chunks")

    def chat_with_reasoning(self, question: str) -> str:
        """Enhanced chat with detailed reasoning"""
        # Search knowledge base
        search_results = self.search_knowledge_base(question)
        
        # Analyze context
        analysis = self.analyze_context(search_results["relevant_chunks"], question)
        
        # Generate final response
        prompt = f"""{self.agent_config['instructions']}
        
        Question: {question}
        
        Retrieved Information: {search_results['relevant_chunks']}
        
        Analysis: {analysis}
        
        Provide a comprehensive answer with clear reasoning:"""
        
        response = self.client.chat.completions.create(
            model=self.agent_config["model"],
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        
        return response.choices[0].message.content

def main():
    print("🏥 Initializing Advanced Medical RAG Chatbot with Agno...")
    
    chatbot = AdvancedRAGChatbot()
    
    print("📚 Loading medical knowledge base...")
    chatbot.load_medical_knowledge("plain_text_crawled_data (1) (1).txt")
    
    print("\n✅ Dr. Chatbot is ready! Ask me any medical question.")
    print("💡 I'll provide detailed reasoning with my answers.")
    print("Type 'quit' to exit.\n")
    
    while True:
        question = input("🤔 Your question: ")
        if question.lower() == 'quit':
            break
        
        print("\n🧠 Analyzing and reasoning...")
        response = chatbot.chat_with_reasoning(question)
        print(f"\n🏥 Dr. Chatbot: {response}\n")
        print("=" * 60)

if __name__ == "__main__":
    main()