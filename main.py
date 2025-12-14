from preprocessing import RunPreProcess

if __name__ == '__main__':
    runner = RunPreProcess("input_data")
    drug_diag_ohe = runner.run()
    drug_diag_ohe.to_csv("/Users/ron/PycharmProjects/Oscar/outputs/drug_diag_ohe.csv")

    print("HY!")





