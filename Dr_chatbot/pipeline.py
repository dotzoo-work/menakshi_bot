import os
import openai
from dotenv import load_dotenv

load_dotenv()

class RAGPipeline:
    def __init__(self):
        # Initialize OpenAI
        self.client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        # Initialize Pinecone
        from pinecone import Pinecone
        pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        
        self.index_name = "rag-index"
        
        # Create or connect to index
        if self.index_name not in pc.list_indexes().names():
            pc.create_index(
                name=self.index_name,
                dimension=1536,
                metric='cosine',
                spec={"serverless": {"cloud": "aws", "region": "us-east-1"}}
            )
        self.index = pc.Index(self.index_name)

    def load_txt_file(self, file_path):
        """Load and chunk text file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Simple chunking
        chunks = []
        words = text.split()
        chunk_size = 300
        
        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)
        
        return chunks

    def embed_and_store(self, chunks):
        """Create embeddings and store in Pinecone"""
        for i, chunk in enumerate(chunks):
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=chunk
            )
            embedding = response.data[0].embedding
            
            self.index.upsert([(
                f"chunk_{i}",
                embedding,
                {"text": chunk}
            )])
        
        print(f"✅ Stored {len(chunks)} chunks in vector database")

    def search(self, query, top_k=3):
        """Search for relevant chunks"""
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
        
        return [match['metadata']['text'] for match in results['matches']]

    def generate_answer(self, query, context):
        """Generate answer with reasoning"""
        prompt = f"""You are Dr. Meenakshi Tomar, DDS - a dental expert. Answer with clear reasoning.

Context: {' '.join(context)}

Question: {query}

Provide a detailed answer with:
1. Direct response
2. Medical reasoning
3. Professional advice

Answer:"""
        
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        
        return response.choices[0].message.content

    def run_pipeline(self, file_path):
        """Complete pipeline: load → embed → ready for chat"""
        print("🔄 Loading text file...")
        chunks = self.load_txt_file(file_path)
        
        print("🔄 Creating embeddings...")
        self.embed_and_store(chunks)
        
        print("✅ Pipeline ready!")

    def chat(self, query):
        """Chat interface"""
        context = self.search(query)
        answer = self.generate_answer(query, context)
        return answer

def main():
    # Initialize pipeline
    pipeline = RAGPipeline()
    
    # Load and process txt file
    pipeline.run_pipeline("plain_text_crawled_data (1) (1).txt")
    
    print("\n🦷 Dental Chatbot Ready!")
    print("Ask any dental question. Type 'quit' to exit.\n")
    
    # Chat loop
    while True:
        question = input("You: ")
        if question.lower() == 'quit':
            break
        
        answer = pipeline.chat(question)
        print(f"\nDr. Tomar: {answer}\n")

if __name__ == "__main__":
    main()