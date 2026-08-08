import asyncio
import os
import sys
import google.generativeai as genai
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Configura l'API key di Gemini
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("Assicurati di aver impostato la variabile d'ambiente GEMINI_API_KEY.")

genai.configure(api_key=GEMINI_API_KEY)

async def main():
    # 1. Configurazione del server MCP (avvia server.py tramite STDIO)
    server_params = StdioServerParameters(
        command=sys.executable,  # Usa l'eseguibile Python corrente
        args=["mcp_server.py"],      # Il tuo file server MCP FastMCP
        env=None
    )

    print("Connessione al server MCP in corso...")
    
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Inizializza la sessione MCP
            await session.initialize()
            print("Connesso con successo al server MCP!\n")

            # 2. Recupera la lista dei tool dal server MCP
            mcp_tools_response = await session.list_tools()
            
            # Converti i tool MCP nel formato compatibile con Google Gemini
            gemini_tools = []
            for tool in mcp_tools_response.tools:
                gemini_tools.append({
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema
                })

            # 3. Inizializza il modello Gemini (Gemini 2.5 Flash o 1.5 Flash)
            # Entrambi sono estremamente veloci, economici e con Free Tier
            model = genai.GenerativeModel(
                model_name="gemini-2.5-flash",
                tools=gemini_tools
            )

            # Avvia la chat
            chat = model.start_chat(enable_automatic_function_calling=False)

            print("=== Agente Legale Demosthenes Avviato ===")
            print("Puoi fare domande sul corpus (scrivi 'exit' per uscire).\n")

            while True:
                user_input = input("Utente: ").strip()
                if user_input.lower() in ["exit", "quit"]:
                    break
                if not user_input:
                    continue

                # Invia la domanda dell'utente a Gemini
                response = chat.send_message(user_input)

                # Loop di gestione del Function Calling (se Gemini richiede di eseguire un tool)
                while response.candidates and response.candidates[0].content.parts:
                    part = response.candidates[0].content.parts[0]
                    
                    # Controlla se il modello vuole chiamare una funzione MCP
                    if hasattr(part, 'function_call') and part.function_call.name:
                        fn_call = part.function_call
                        tool_name = fn_call.name
                        tool_args = dict(fn_call.args)

                        print(f"\n[LLM -> MCP Tool Call]: Invoco '{tool_name}' con argomenti: {tool_args}")

                        # Esegui la funzione sul Server MCP
                        mcp_result = await session.call_tool(tool_name, tool_args)
                        
                        # Estrai il testo restituito dal tool
                        tool_output_text = "\n".join([c.text for c in mcp_result.content if c.type == "text"])
                        print(f"[MCP Tool Output]: Ricevuti {len(tool_output_text)} caratteri.\n")

                        # Invia la risposta del tool indietro a Gemini
                        response = chat.send_message(
                            genai.types.Content(
                                parts=[
                                    genai.types.Part.from_function_response(
                                        name=tool_name,
                                        response={"result": tool_output_text}
                                    )
                                ]
                            )
                        )
                    else:
                        # Se il modello restituisce una risposta di testo finale
                        break

                print(f"\nAgente Gemini: {response.text}\n" + "-"*50)

if __name__ == "__main__":
    asyncio.run(main())