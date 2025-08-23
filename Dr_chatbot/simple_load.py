import os
import openai
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

def simple_load_data():
    try:
        print("🔄 Loading data to existing Pinecone index...")
        
        # Initialize clients
        client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        
        # Use existing index
        index = pc.Index("rag-index")
        
        # Load text file
        with open("plain_text_crawled_data (1) (1).txt", 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Simple chunking
        chunks = []
        words = text.split()
        chunk_size = 300
        
        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)
        
        print(f"📝 Created {len(chunks)} chunks")
        
        # Embed and store chunks
        for i, chunk in enumerate(chunks):
            try:
                response = client.embeddings.create(
                    model="text-embedding-3-small",
                    input=chunk
                )
                embedding = response.data[0].embedding
                
                index.upsert([(
                    f"chunk_{i}",
                    embedding,
                    {"text": chunk}
                )])
                
                if i % 10 == 0:
                    print(f"✅ Processed {i+1}/{len(chunks)} chunks")
                    
            except Exception as e:
                print(f"❌ Error processing chunk {i}: {e}")
                continue
        
        print("✅ Data loading completed!")
        
        # Check final stats
        stats = index.describe_index_stats()
        print(f"📊 Total vectors: {stats['total_vector_count']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    simple_load_data()