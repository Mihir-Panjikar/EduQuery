"""
Custom BetterStack handler that works reliably with the correct endpoint.
This replaces the problematic LogtailHandler with a direct HTTP implementation.
"""

import logging
import requests
from datetime import datetime


class CustomBetterStackHandler(logging.Handler):
    """
    Custom logging handler for BetterStack that uses direct HTTP requests.
    This handler mimics the exact working curl request format.
    """
    
    def __init__(self, source_token: str, endpoint: str = "https://s1532510.eu-nbg-2.betterstackdata.com"):
        """
        Initialize the custom BetterStack handler.
        
        Args:
            source_token: BetterStack source token
            endpoint: BetterStack endpoint URL
        """
        super().__init__()
        self.source_token = source_token
        self.endpoint = endpoint
        self.session = requests.Session()
        
        # Set up session headers
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.source_token}'
        })
        
    def emit(self, record: logging.LogRecord) -> None:
        """
        Emit a log record to BetterStack using direct HTTP request.
        
        Args:
            record: The log record to emit
        """
        try:
            # Format the log message - this handles exceptions and tracebacks
            message = self.format(record)
            
            # Create basic payload exactly like working curl
            payload = {
                "dt": datetime.utcnow().strftime('%Y-%m-%d %T UTC'),
                "message": message,
                "level": record.levelname.lower(),
                "logger": record.name
            }
            
            # Safely add standard attributes
            try:
                payload["module"] = str(getattr(record, 'module', ''))
                payload["funcName"] = str(getattr(record, 'funcName', ''))
                payload["lineno"] = str(getattr(record, 'lineno', 0))
                payload["pathname"] = str(getattr(record, 'pathname', ''))
            except Exception:
                pass  # Skip if any attribute access fails
            
            # Safely add extra attributes if present
            try:
                if hasattr(record, '__dict__'):
                    for key, value in record.__dict__.items():
                        # Skip standard logging attributes and problematic ones
                        if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 
                                     'pathname', 'filename', 'module', 'lineno', 'funcName', 
                                     'created', 'msecs', 'relativeCreated', 'thread', 
                                     'threadName', 'processName', 'process', 'getMessage', 
                                     'exc_info', 'exc_text', 'stack_info']:
                            try:
                                # Convert to string and limit length to avoid issues
                                str_value = str(value)
                                if len(str_value) > 1000:  # Limit very long values
                                    str_value = str_value[:1000] + "..."
                                payload[key] = str_value
                            except Exception:
                                payload[key] = f"<{type(value).__name__}>"  # Fallback
            except Exception:
                pass  # Skip extra attributes if any issues
            
            # Send to BetterStack with retry logic
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    response = self.session.post(
                        self.endpoint,
                        json=payload,
                        verify=False,  # Disable SSL verification if needed
                        timeout=10
                    )
                    
                    # Check response
                    if response.status_code in [200, 202]:
                        break  # Success, exit retry loop
                    else:
                        # Print error but continue
                        import sys
                        print(f"⚠️ BetterStack log send failed (attempt {attempt+1}): {response.status_code} - {response.text}", 
                              file=sys.stderr)
                        if attempt == max_retries - 1:  # Last attempt
                            print(f"🔍 Failed payload: {payload}", file=sys.stderr)
                            
                except requests.exceptions.RequestException as req_e:
                    import sys
                    print(f"⚠️ BetterStack network error (attempt {attempt+1}): {req_e}", file=sys.stderr)
                    if attempt < max_retries - 1:
                        import time
                        time.sleep(0.5)  # Brief delay before retry
                    
        except Exception as e:
            # Handle errors gracefully without recursive logging
            import sys
            import traceback
            print(f"❌ CustomBetterStackHandler error: {e}", file=sys.stderr)
            print(f"🔍 Record: {record.__dict__}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            
    def close(self) -> None:
        """Close the handler and clean up resources."""
        try:
            if hasattr(self, 'session'):
                self.session.close()
        except Exception:
            pass
        super().close()