import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

def check_pinecone_data():
    try:
        # Initialize Pinecone
        pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        
        index_name = "rag-index"
        
        # Check if index exists
        indexes = pc.list_indexes().names()
        print(f"Available indexes: {indexes}")
        
        if index_name not in indexes:
            print(f"❌ Index '{index_name}' does not exist")
            return False
        
        # Connect to index
        index = pc.Index(index_name)
        
        # Check index stats
        stats = index.describe_index_stats()
        print(f"📊 Index stats: {stats}")
        
        total_vectors = stats['total_vector_count']
        print(f"📈 Total vectors in database: {total_vectors}")
        
        if total_vectors > 0:
            print("✅ Data is loaded in Pinecone!")
            return True
        else:
            print("❌ No data found in Pinecone")
            return False
            
    except Exception as e:
        print(f"❌ Error checking Pinecone: {e}")
        return False

def load_data_to_pinecone():
    try:
        print("🔄 Loading data to Pinecone...")
        from pipeline import RAGPipeline
        
        pipeline = RAGPipeline()
        pipeline.run_pipeline("plain_text_crawled_data (1) (1).txt")
        
        print("✅ Data loaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False

if __name__ == "__main__":
    print("🔍 Checking Pinecone data...")
    
    data_exists = check_pinecone_data()
    
    if not data_exists:
        print("\n🔄 Data not found. Loading data now...")
        load_data_to_pinecone()
        
        print("\n🔍 Checking again...")
        check_pinecone_data()
    else:
        print("\n✅ Your data is already loaded in Pinecone!")