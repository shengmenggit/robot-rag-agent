from getpass import getpass
from pathlib import Path

import pymysql

from dotenv import set_key
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError


BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

HOST = "127.0.0.1"
PORT = 3306

DATABASE_NAME = "robot_rag"
APP_USER = "robot_rag_app"


def create_database_and_user(root_password, app_password):

    with pymysql.connect(
        host=HOST,
        port=PORT,
        user="root",
        password=root_password,
        charset="utf8mb4",
        autocommit=True,
        connect_timeout=10
    ) as connection:

        print("MySQL 管理员连接成功。")

        with connection.cursor() as cursor:

            cursor.execute(
                "CREATE DATABASE IF NOT EXISTS `robot_rag` "
                "CHARACTER SET utf8mb4 "
                "COLLATE utf8mb4_unicode_ci"
            )

            cursor.execute(
                "SELECT 1 FROM mysql.user "
                "WHERE User = %s AND Host = %s",
                (APP_USER, HOST)
            )

            existing_user = cursor.fetchone()

            if existing_user:

                print(
                    "项目账号已存在，"
                    "将用你输入的原密码验证连接。"
                )

            else:

                cursor.execute(
                    "CREATE USER %s@%s IDENTIFIED BY %s",
                    (APP_USER, HOST, app_password)
                )

                print("项目账号创建成功。")

            cursor.execute(
                "GRANT SELECT, INSERT, UPDATE, DELETE, "
                "CREATE, INDEX, REFERENCES "
                "ON `robot_rag`.* TO %s@%s",
                (APP_USER, HOST)
            )

    print("项目数据库和权限配置完成。")


def verify_app_connection(app_password):

    # URL.create 可以正确处理密码中的特殊字符
    url = URL.create(
        drivername="mysql+pymysql",
        username=APP_USER,
        password=app_password,
        host=HOST,
        port=PORT,
        database=DATABASE_NAME,
        query={"charset": "utf8mb4"}
    )

    engine = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args={"connect_timeout": 10}
    )

    try:

        with engine.connect() as connection:

            row = connection.execute(
                text(
                    "SELECT DATABASE() AS database_name, "
                    "CURRENT_USER() AS account_name, "
                    "VERSION() AS server_version"
                )
            ).mappings().one()

            print("项目账号连接成功。")
            print("当前数据库：", row["database_name"])
            print("当前账号：", row["account_name"])
            print("MySQL版本：", row["server_version"])

    finally:

        engine.dispose()


def save_configuration(app_password):

    settings = {
        "MYSQL_HOST": HOST,
        "MYSQL_PORT": str(PORT),
        "MYSQL_DATABASE": DATABASE_NAME,
        "MYSQL_USER": APP_USER,
        "MYSQL_PASSWORD": app_password
    }

    for key, value in settings.items():

        success, _, _ = set_key(
            str(ENV_PATH),
            key,
            value,
            quote_mode="always"
        )

        if not success:
            raise OSError("数据库配置写入失败。")

    print("数据库连接配置已保存到项目 .env。")


def main():

    root_password = getpass(
        "请输入安装时设置的 MySQL root 密码："
    )

    app_password = getpass(
        "请为项目账号 robot_rag_app 设置密码"
        "（账号已存在时输入原密码）："
    )

    confirmation = getpass("请再次输入项目账号密码：")

    if not root_password or not app_password:

        print("密码不能为空，请重新运行。")
        return

    if app_password != confirmation:

        print("两次项目账号密码不一致，请重新运行。")
        return

    try:

        create_database_and_user(
            root_password,
            app_password
        )

        verify_app_connection(app_password)

        # 只有项目账号连接成功，才写入配置
        save_configuration(app_password)

    except pymysql.MySQLError as error:

        print("MySQL 操作失败，错误码：", error.args[0])
        print("请把错误码和失败前的提示发来，不要发送密码。")
        return

    except SQLAlchemyError as error:

        original_error = getattr(error, "orig", None)
        error_args = getattr(original_error, "args", ())

        print("项目账号连接验证失败。")

        if error_args:
            print("数据库错误码：", error_args[0])

        print("请确认输入的是项目账号对应的密码。")
        return

    except OSError:

        print(
            "配置文件写入失败，"
            "请检查项目目录和 .env 是否可写。"
        )
        return

    print("\nMySQL 项目初始化完成。")


if __name__ == "__main__":
    main()