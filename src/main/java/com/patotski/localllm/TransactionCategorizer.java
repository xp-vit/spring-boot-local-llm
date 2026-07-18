package com.patotski.localllm;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;

/**
 * Categorizes raw bank-statement lines with a local Ollama model.
 * The transaction text never leaves this machine.
 */
@Service
public class TransactionCategorizer {

    private static final String SYSTEM = """
            You categorize bank transactions for a personal budgeting app.
            Extract the merchant name, the amount as a positive number, and the
            date in ISO format (yyyy-MM-dd). Pick exactly one category from the
            allowed list. Keep reasoning to one short sentence.
            """;

    private final ChatClient chatClient;

    public TransactionCategorizer(ChatClient.Builder builder) {
        this.chatClient = builder.defaultSystem(SYSTEM).build();
    }

    public CategorizedTransaction categorize(String rawStatementLine) {
        return chatClient.prompt()
                .user(u -> u.text("Bank statement line: {line}").param("line", rawStatementLine))
                .call()
                .entity(CategorizedTransaction.class);
    }

    public Flux<String> explainStreaming(String rawStatementLine) {
        return chatClient.prompt()
                .user(u -> u.text("Explain in two sentences how you would categorize: {line}")
                        .param("line", rawStatementLine))
                .stream()
                .content();
    }
}
