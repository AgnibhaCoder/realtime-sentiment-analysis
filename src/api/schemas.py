from pydantic import BaseModel,Field

class SentimentRequest(BaseModel):
    text:str=Field(
        ...,
        min_length=1,
        max_length=500,
        description="the tweet or headline text to analyze",
        examples=["I love this project idea!"]
    )
    
class SentimentResponse(BaseModel):
    """
    data structure for outgoing prediction response
    """
    text:str
    sentiment:str
    confidence:float=Field(...,ge=0,le=1)

    class Config:
        """
        this helps fastapi generate cleaner documentation
        """
        json_schema_extra={
            "example":{
                "text":"I love this project idea!",
                "sentiment":"positive",
                "confidence":0.9845
            }
        }
