package com.patotski.localllm;

/**
 * Structured output target. Spring AI's BeanOutputConverter generates a JSON
 * schema from this record and instructs the model to conform to it.
 */
public record CategorizedTransaction(
        String merchant,
        double amount,
        String date,
        Category category,
        String reasoning) {

    public enum Category {
        GROCERIES,
        DINING,
        TRANSPORT,
        UTILITIES,
        RENT,
        HEALTHCARE,
        ENTERTAINMENT,
        SHOPPING,
        INCOME,
        OTHER
    }
}
