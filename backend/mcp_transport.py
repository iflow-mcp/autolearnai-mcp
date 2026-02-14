"""
MCP Transport layer implementation for AutoLearn.

Supports stdio and HTTP transports as defined in the MCP specification.
"""

import asyncio
import sys
import json
import logging
from typing import Optional, Callable, Any
from abc import ABC, abstractmethod

from .mcp_protocol import MCPProtocolHandler

logger = logging.getLogger(__name__)


class MCPTransport(ABC):
    """Abstract base class for MCP transport implementations."""

    def __init__(self, protocol_handler: MCPProtocolHandler):
        self.protocol_handler = protocol_handler
        self.running = False

    @abstractmethod
    async def start(self):
        """Start the transport layer."""
        pass

    @abstractmethod
    async def stop(self):
        """Stop the transport layer."""
        pass


class MCPStdioTransport(MCPTransport):
    """
    MCP stdio transport implementation.

    This transport communicates over stdin/stdout using JSON-RPC messages,
    one message per line. This is the primary transport for desktop MCP clients
    like Claude Desktop.
    """

    def __init__(self, protocol_handler: MCPProtocolHandler):
        super().__init__(protocol_handler)
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None

    async def start(self):
        """Start stdio transport - read from stdin, write to stdout."""
        logger.info("Starting MCP stdio transport")
        self.running = True

        try:
            # Create reader for stdin
            self.reader = asyncio.StreamReader()

            # Create writer for stdout
            loop = asyncio.get_event_loop()
            reader_protocol = asyncio.StreamReaderProtocol(self.reader)

            # Connect stdin to reader
            await loop.connect_read_pipe(lambda: reader_protocol, sys.stdin)

            # Connect writer to stdout
            transport, protocol = await loop.connect_write_pipe(
                lambda: asyncio.StreamReaderProtocol(self.reader),
                sys.stdout
            )
            self.writer = asyncio.StreamWriter(transport, protocol, self.reader, loop)

            # Send server ready message
            logger.info("MCP stdio transport ready - waiting for client connection")

            # Message processing loop
            await self._message_loop()

        except Exception as e:
            logger.error(f"MCP stdio transport error: {str(e)}")
            raise
        finally:
            self.running = False
            if self.writer:
                self.writer.close()
                await self.writer.wait_closed()

    async def stop(self):
        """Stop stdio transport."""
        logger.info("Stopping MCP stdio transport")
        self.running = False
        if self.writer:
            self.writer.close()
            await self.writer.wait_closed()

    async def _message_loop(self):
        """Main message processing loop."""
        while self.running and self.reader:
            try:
                # Read line from stdin
                line = await self.reader.readline()
                if not line:  # EOF
                    logger.info("MCP client disconnected (EOF)")
                    break

                message = line.decode('utf-8').strip()
                if not message:
                    continue

                logger.debug(f"Received: {message}")

                # Handle the message
                response = await self.protocol_handler.handle_message(message)

                # Send response if there is one (not for notifications)
                if response and self.writer:
                    logger.debug(f"Sending: {response}")
                    self.writer.write((response + '\n').encode('utf-8'))
                    await self.writer.drain()

            except asyncio.CancelledError:
                logger.info("MCP transport cancelled")
                break
            except Exception as e:
                logger.error(f"Error in message loop: {str(e)}")
                # Continue processing other messages
                continue

        logger.info("MCP message loop ended")

    async def send_notification(self, notification: str):
        """Send a notification message to the client."""
        if self.writer and self.running:
            logger.debug(f"Sending notification: {notification}")
            self.writer.write((notification + '\n').encode('utf-8'))
            await self.writer.drain()


class MCPHTTPTransport(MCPTransport):
    """
    MCP HTTP transport implementation.

    This transport communicates over HTTP using JSON-RPC messages.
    This is useful for web-based MCP clients.
    """

    def __init__(self, protocol_handler: MCPProtocolHandler, host: str = "localhost", port: int = 8001):
        super().__init__(protocol_handler)
        self.host = host
        self.port = port
        self.app = None
        self.server = None

    async def start(self):
        """Start HTTP transport - run a FastAPI server."""
        logger.info(f"Starting MCP HTTP transport on {self.host}:{self.port}")
        self.running = True

        try:
            from fastapi import FastAPI, Request
            from fastapi.responses import JSONResponse
            import uvicorn

            # Create FastAPI app
            self.app = FastAPI(title="AutoLearn MCP Server")

            @self.app.post("/mcp")
            async def handle_mcp(request: Request):
                """Handle MCP JSON-RPC requests."""
                try:
                    body = await request.body()
                    message = body.decode('utf-8')
                    logger.debug(f"HTTP received: {message}")

                    # Handle the message
                    response = await self.protocol_handler.handle_message(message)

                    if response:
                        logger.debug(f"HTTP sending: {response}")
                        return JSONResponse(content=json.loads(response))
                    else:
                        return JSONResponse(content={}, status_code=204)

                except Exception as e:
                    logger.error(f"HTTP request error: {str(e)}")
                    return JSONResponse(
                        content={"error": {"code": -32603, "message": str(e)}},
                        status_code=500
                    )

            @self.app.get("/health")
            async def health_check():
                """Health check endpoint."""
                return {"status": "healthy", "transport": "http"}

            # Start server
            config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="info")
            self.server = uvicorn.Server(config)
            await self.server.serve()

        except Exception as e:
            logger.error(f"MCP HTTP transport error: {str(e)}")
            raise
        finally:
            self.running = False

    async def stop(self):
        """Stop HTTP transport."""
        logger.info("Stopping MCP HTTP transport")
        self.running = False
        if self.server:
            self.server.should_exit = True


class MCPServer:
    """MCP Server that manages transport and protocol."""

    def __init__(self, skill_engine, transport_type: str = "stdio", **kwargs):
        """
        Initialize MCP server.

        Args:
            skill_engine: The skill engine that provides MCP tools
            transport_type: The transport type ("stdio" or "http")
            **kwargs: Additional transport-specific arguments
        """
        # Create protocol handler
        self.protocol_handler = MCPProtocolHandler(skill_engine)

        # Create transport
        if transport_type == "stdio":
            self.transport = MCPStdioTransport(self.protocol_handler)
        elif transport_type == "http":
            self.transport = MCPHTTPTransport(
                self.protocol_handler,
                host=kwargs.get("http_host", "localhost"),
                port=kwargs.get("http_port", 8001)
            )
        else:
            raise ValueError(f"Unknown transport type: {transport_type}")

        logger.info(f"MCP Server created with {transport_type} transport")

    async def run(self):
        """Run the MCP server."""
        await self.transport.start()