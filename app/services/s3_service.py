import boto3
import logging
from typing import List, Dict
from botocore.exceptions import ClientError
from utils.config import settings

logger = logging.getLogger(__name__)

class S3Service:
    """Service for interacting with AWS S3"""
    
    def __init__(self):
        """Initialize S3 client"""
        session_kwargs = {
            'region_name': settings.AWS_REGION
        }
        
        # Add credentials if provided (otherwise uses IAM role or default profile)
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            session_kwargs['aws_access_key_id'] = settings.AWS_ACCESS_KEY_ID
            session_kwargs['aws_secret_access_key'] = settings.AWS_SECRET_ACCESS_KEY
        
        self.s3_client = boto3.client('s3', **session_kwargs)
        self.bucket_name = settings.S3_BUCKET_NAME
        
        logger.info(f"S3 service initialized for bucket: {self.bucket_name}")
    
    def list_documents(self, prefix: str = "enriched/") -> List[Dict]:
        """
        List all documents in the S3 bucket
        
        NOTE: This is a SYNCHRONOUS method (boto3 is not async)
        
        Args:
            prefix: S3 prefix to filter (default: "enriched/")
            
        Returns:
            List of document information dictionaries
        """
        try:
            documents = []
            
            # Use paginator to handle large number of files
            paginator = self.s3_client.get_paginator('list_objects_v2')
            pages = paginator.paginate(Bucket=self.bucket_name, Prefix=prefix)
            
            for page in pages:
                if 'Contents' not in page:
                    continue
                    
                for obj in page['Contents']:
                    key = obj['Key']
                    
                    # Skip directories
                    if key.endswith('/'):
                        continue
                    
                    # Extract filename
                    filename = key.split('/')[-1]
                    
                    documents.append({
                        'key': key,
                        'filename': filename.replace('.txt', ''),
                        'size': obj['Size'],
                        'last_modified': obj['LastModified'].isoformat(),
                        'uri': f"s3://{self.bucket_name}/{key}"
                    })
            
            logger.info(f"Listed {len(documents)} documents from S3")
            return documents
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            logger.error(f"S3 ClientError ({error_code}): {str(e)}")
            
            if error_code == 'NoSuchBucket':
                raise ValueError(f"S3 bucket '{self.bucket_name}' does not exist")
            elif error_code == 'AccessDenied':
                raise PermissionError(f"Access denied to S3 bucket '{self.bucket_name}'")
            else:
                raise
                
        except Exception as e:
            logger.error(f"Error listing S3 documents: {str(e)}", exc_info=True)
            raise
    
    def get_document_content(self, key: str) -> str:
        """
        Retrieve content of a specific document
        
        NOTE: This is a SYNCHRONOUS method
        
        Args:
            key: S3 object key
            
        Returns:
            Document content as string
        """
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
            content = response['Body'].read().decode('utf-8')
            
            logger.info(f"Retrieved document: {key}")
            return content
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            logger.error(f"S3 ClientError ({error_code}): {str(e)}")
            
            if error_code == 'NoSuchKey':
                raise FileNotFoundError(f"Document '{key}' not found in S3")
            else:
                raise
                
        except Exception as e:
            logger.error(f"Error retrieving document: {str(e)}", exc_info=True)
            raise
    
    def upload_document(self, content: str, key: str) -> Dict:
        """
        Upload a document to S3
        
        NOTE: This is a SYNCHRONOUS method
        
        Args:
            content: Document content
            key: S3 object key
            
        Returns:
            Upload result information
        """
        try:
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=key,
                Body=content.encode('utf-8'),
                ContentType='text/plain'
            )
            
            logger.info(f"Uploaded document: {key}")
            return {
                'key': key,
                'uri': f"s3://{self.bucket_name}/{key}",
                'status': 'uploaded'
            }
            
        except Exception as e:
            logger.error(f"Error uploading document: {str(e)}", exc_info=True)
            raise
    
    def delete_document(self, key: str) -> Dict:
        """
        Delete a document from S3
        
        NOTE: This is a SYNCHRONOUS method
        
        Args:
            key: S3 object key
            
        Returns:
            Deletion result information
        """
        try:
            self.s3_client.delete_object(
                Bucket=self.bucket_name,
                Key=key
            )
            
            logger.info(f"Deleted s3://{self.bucket_name}/{key}")
            
            return {
                'bucket': self.bucket_name,
                'key': key,
                'status': 'deleted'
            }
            
        except ClientError as e:
            logger.error(f"Error deleting document: {str(e)}")
            raise
    
    def get_document_url(self, key: str, expiration: int = 3600) -> str:
        """
        Generate a presigned URL for document access
        
        NOTE: This is a SYNCHRONOUS method
        
        Args:
            key: S3 object key
            expiration: URL expiration time in seconds (default 1 hour)
            
        Returns:
            Presigned URL
        """
        try:
            url = self.s3_client.generate_presigned_url(
                'get_object',
                Params={
                    'Bucket': self.bucket_name,
                    'Key': key
                },
                ExpiresIn=expiration
            )
            
            logger.info(f"Generated presigned URL for {key}")
            return url
            
        except ClientError as e:
            logger.error(f"Error generating presigned URL: {str(e)}")
            raise