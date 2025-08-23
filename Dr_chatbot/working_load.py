import os
import openai
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

def load_data_old_api():
    try:
        print("🔄 Loading data with old OpenAI API...")
        
        # Set OpenAI API key (old way)
        openai.api_key = os.getenv('OPENAI_API_KEY')
        
        # Initialize Pinecone
        pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        
        index_name = "rag-index"
        
        # Check if index exists, create if not
        existing_indexes = pc.list_indexes().names()
        print(f"📊 Available indexes: {existing_indexes}")
        
        if index_name not in existing_indexes:
            print(f"❌ Index '{index_name}' not found. Creating new index...")
            pc.create_index(
                name=index_name,
                dimension=1536,  # ada-002 embedding dimension
                metric='cosine',
                spec={"serverless": {"cloud": "aws", "region": "us-east-1"}}
            )
            print(f"✅ Created index '{index_name}'")
        else:
            print(f"✅ Using existing index '{index_name}'")
            
        index = pc.Index(index_name)
        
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
        
        # Embed and store chunks (old API)
        for i, chunk in enumerate(chunks):
            try:
                response = openai.Embedding.create(
                    model="text-embedding-ada-002",
                    input=chunk
                )
                embedding = response['data'][0]['embedding']
                
                index.upsert([(
                    f"chunk_{i}",
                    embedding,
                    {"text": chunk}
                )])
                
                if i % 5 == 0:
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
    load_data_old_api()